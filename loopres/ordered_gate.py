"""Ordered SOFTOR gates on a repeated, otherwise stock Qwen3 core.

The first core invocation is a direct pass. Later invocations retain the old
state with r = p + beta * r_previous * (1-p), with one beta per token and an
ordered p per hidden chunk. The ordered projection has C slots; an inclusive
reverse cumulative sum locks chunk zero to one. All gate arithmetic and gate
parameters are FP32.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3Model, Qwen3PreTrainedModel


class OrderedGateConfig(Qwen3Config):
    model_type = 'loopres_ordered_gate'

    def __init__(self, steps=3, loop_layers=(7, 21), gate_chunks=16,
                 gate_type='ordered', beta_mode='token_dynamic', beta_init=.5,
                 p_bias_init_last=.25, gate_layout='inclusive_locked_first', **kwargs):
        if {'p_init_first', 'p_init_last'} & kwargs.keys():
            raise ValueError('The old 17-slot initialization is unsupported; use p_bias_init_last with the 16-slot layout')
        if gate_layout != 'inclusive_locked_first':
            raise ValueError('gate_layout must be inclusive_locked_first')
        if (isinstance(p_bias_init_last, bool) or not isinstance(p_bias_init_last, (int, float))
                or not math.isfinite(p_bias_init_last)):
            raise ValueError('p_bias_init_last must be a finite number')
        super().__init__(**kwargs)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError('steps must be a positive integer')
        first, last = loop_layers
        if not (0 <= first < last <= self.num_hidden_layers):
            raise ValueError('loop_layers must be a nonempty interval inside the decoder')
        if not isinstance(gate_chunks, int) or gate_chunks < 2 or self.hidden_size % gate_chunks:
            raise ValueError('gate_chunks must be >=2 and divide hidden_size')
        if gate_type not in ('ordered', 'unordered', 'scalar'):
            raise ValueError('Unknown gate_type')
        if beta_mode not in ('token_dynamic', 'global_scalar', 'fixed_zero', 'fixed_one'):
            raise ValueError('Unknown beta_mode; no-decay is fixed_one')
        if not 0 < beta_init < 1:
            raise ValueError('beta_init must be inside (0,1)')
        self.steps, self.loop_layers = steps, list(loop_layers)
        self.gate_chunks, self.gate_type = gate_chunks, gate_type
        self.beta_mode, self.beta_init = beta_mode, beta_init
        self.p_bias_init_last = p_bias_init_last
        self.gate_layout = gate_layout

    @property
    def effective_layers(self):
        first, last = self.loop_layers
        return self.num_hidden_layers + (self.steps - 1) * (last - first)


class OrderedGate(nn.Module):
    """Gate outputs are [batch, tokens, chunks], beta [batch, tokens, 1]."""

    def __init__(self, config):
        super().__init__()
        self.chunks, self.hidden = config.gate_chunks, config.hidden_size
        self.eps, self.gate_type = config.rms_norm_eps, config.gate_type
        self.beta_mode = config.beta_mode
        self.p_bias_init_last, self.beta_init = config.p_bias_init_last, config.beta_init
        size = 1 if self.gate_type == 'scalar' else self.chunks
        self.p_projection = nn.Linear(3 * self.hidden, size, dtype=torch.float32)
        if self.beta_mode == 'token_dynamic':
            self.beta_projection = nn.Linear(3 * self.hidden, 1, dtype=torch.float32)
        elif self.beta_mode == 'global_scalar':
            self.beta_logit = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.p_projection.weight.zero_()
        self.p_projection.bias.zero_()
        self.p_projection.bias[-1] = self.p_bias_init_last
        logit = math.log(self.beta_init / (1 - self.beta_init))
        if self.beta_mode == 'token_dynamic':
            self.beta_projection.weight.zero_()
            self.beta_projection.bias.fill_(logit)
        elif self.beta_mode == 'global_scalar':
            self.beta_logit.fill_(logit)

    def _apply(self, fn, recurse=True):
        # .half()/.bfloat16() must preserve the small FP32 gate, including in
        # save_pretrained copies. FSDP gives this module a separate FP32 policy.
        def keep_fp32(value):
            converted = fn(value)
            if value.is_floating_point() and converted.is_floating_point():
                if value.device.type == 'meta':
                    return converted.to(torch.float32)
                return value.to(device=converted.device, dtype=torch.float32)
            return converted
        return super()._apply(keep_fp32, recurse=recurse)

    def forward(self, prelude, previous, candidate, r_previous=None):
        with torch.autocast(device_type=candidate.device.type, enabled=False):
            def norm(value):
                value = value.float()
                return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
            inputs = torch.cat((norm(prelude), norm(previous), norm(candidate)), dim=-1)
            logits = self.p_projection(inputs)
            if self.gate_type == 'ordered':
                mass = logits.softmax(dim=-1)
                # p_c = sum(q_j, j >= c). Set p_0 exactly to one rather than
                # relying on the softmax sum to round to one in FP32.
                tail = mass[..., 1:].flip(-1).cumsum(-1).flip(-1).clamp(0., 1.)
                p = torch.cat((torch.ones_like(mass[..., :1]), tail), dim=-1)
            else:
                p = logits.sigmoid().expand(*logits.shape[:-1], self.chunks)
            if self.beta_mode == 'token_dynamic':
                beta = self.beta_projection(inputs).sigmoid()
            elif self.beta_mode == 'global_scalar':
                beta = self.beta_logit.sigmoid().expand(*inputs.shape[:-1], 1)
            else:
                beta = inputs.new_full((*inputs.shape[:-1], 1), float(self.beta_mode == 'fixed_one'))
            retained = p if r_previous is None else p + beta * r_previous * (1 - p)
            if r_previous is None:
                state = candidate
            else:
                shape = (*previous.shape[:-1], self.chunks, self.hidden // self.chunks)
                weight = retained.unsqueeze(-1)
                state = (weight * previous.float().reshape(shape) +
                         (1 - weight) * candidate.float().reshape(shape)).reshape_as(candidate).to(candidate.dtype)
        return state, p, beta, retained


class OrderedGateModel(Qwen3Model):
    config_class = OrderedGateConfig

    def __init__(self, config):
        super().__init__(config)
        self.gate = OrderedGate(config)
        self.collect_gate_stats = False
        self.gate_moments = {}
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, OrderedGate):
            module.reset_parameters()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=None, cache_position=None, inputs_embeds=None, **_: Any):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Specify exactly one of input_ids and inputs_embeds')
        prelude = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if self.training and self.gradient_checkpointing:
            use_cache = False
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if cache_position is None:
            past = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past, past + prelude.shape[1], device=prelude.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        attention = dict(position_ids=position_ids,
            position_embeddings=self.rotary_emb(prelude, position_ids),
            attention_mask=self._update_causal_mask(attention_mask, prelude, cache_position, past_key_values, False),
            past_key_value=past_key_values, cache_position=cache_position, use_cache=use_cache)
        first, last = self.config.loop_layers
        # Coda slots are derived on every call. A fresh cache is required if K changes.
        for index in range(last, len(self.layers)):
            self.layers[index].self_attn.layer_idx = index + (self.config.steps - 1) * (last - first)
        for layer in self.layers[:first]:
            prelude = layer(prelude, **attention)[0]
        state, retained = prelude, None
        self.gate_moments = {}
        for step in range(self.config.steps):
            previous = state
            candidate = state
            for index in range(first, last):
                self.layers[index].self_attn.layer_idx = index + step * (last - first)
                candidate = self.layers[index](candidate, **attention)[0]
            args = (prelude, previous, candidate, retained)
            if self.training and self.gradient_checkpointing:
                state, p, beta, retained = checkpoint(self.gate, *args, use_reentrant=False)
            else:
                state, p, beta, retained = self.gate(*args)
            if self.collect_gate_stats:
                with torch.no_grad():
                    for name, value in [('p', p), ('r', retained), ('beta', beta)]:
                        flat = value.detach().reshape(-1, value.shape[-1])
                        for chunk in range(flat.shape[-1]):
                            part = flat[:, chunk].double()
                            key = f'gate/{name}{step + 1}' + (f'_chunk{chunk}' if name != 'beta' else '')
                            self.gate_moments[key] = torch.stack((part.sum(), part.square().sum(), part.new_tensor(part.numel())))
                    relative = ((state.float() - previous.float()).norm(dim=-1) /
                                previous.float().norm(dim=-1).clamp_min(1e-8)).flatten().double()
                    self.gate_moments[f'gate/update{step + 1}'] = torch.stack((relative.sum(), relative.square().sum(), relative.new_tensor(relative.numel())))
        for layer in self.layers[last:]:
            state = layer(state, **attention)[0]
        return BaseModelOutputWithPast(last_hidden_state=self.norm(state),
            past_key_values=past_key_values if use_cache else None)


class OrderedGateForCausalLM(Qwen3ForCausalLM):
    config_class = OrderedGateConfig
    _keep_in_fp32_modules = ['gate']

    def __init__(self, config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = OrderedGateModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, OrderedGate):
            module.reset_parameters()


AutoConfig.register(OrderedGateConfig.model_type, OrderedGateConfig)
AutoModelForCausalLM.register(OrderedGateConfig, OrderedGateForCausalLM)


def build_ordered_gate(name, attention, options, dtype):
    unknown = set(options) - {'baseline', 'steps', 'loop_layers', 'gate_chunks', 'gate_type',
                              'beta_mode', 'beta_init', 'p_bias_init_last', 'gate_layout'}
    if unknown:
        raise ValueError(f'Unknown ordered gate settings: {sorted(unknown)}')
    options = dict(options)
    if options.pop('baseline') != 'ordered_gate':
        raise ValueError('Expected baseline=ordered_gate')
    settings = AutoConfig.from_pretrained(name).to_dict()
    settings.pop('model_type', None)
    config = OrderedGateConfig(**(settings | options))
    return OrderedGateForCausalLM.from_pretrained(name, config=config,
        torch_dtype=dtype, attn_implementation=attention)
