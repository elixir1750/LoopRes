"""Huginn/Ouro retrofits from LoopRes, arXiv:2611.31094v2, Appendix A.2.

Huginn uses zero initial state and a stable diagonal retention, initialized at
sqrt(1/5), plus an identity-initialized input injection. Ouro normalizes each
whole-stack loop output and trains with the uniform mean of loop token losses.
Both use distinct KV-cache slots for every physical-layer/loop invocation.
"""
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3Model, Qwen3PreTrainedModel


class RecurrentConfig(Qwen3Config):
    model_type = 'loopres_baseline'

    def __init__(self, baseline='huginn', steps=3, loop_layers=(7, 21), retention_init=math.sqrt(.2), **kwargs):
        super().__init__(**kwargs)
        if baseline not in ('huginn', 'ouro'):
            raise ValueError('baseline must be huginn or ouro')
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('steps must be a positive integer')
        first, last = loop_layers
        if not (0 <= first < last <= self.num_hidden_layers):
            raise ValueError('loop_layers must be a nonempty interval inside the decoder')
        if baseline == 'ouro' and (first, last) != (0, self.num_hidden_layers):
            raise ValueError('Ouro must loop the whole decoder stack')
        if not 0 < retention_init < 1:
            raise ValueError('retention_init must be inside (0,1)')
        self.baseline = baseline
        self.steps = steps
        self.loop_layers = list(loop_layers)
        self.retention_init = retention_init

    @property
    def effective_layers(self):
        first, last = self.loop_layers
        return self.num_hidden_layers + (self.steps - 1) * (last - first)


class DiagonalInjection(nn.Module):
    """Parcae ZOH retention exp(-Delta*exp(a)) and Euler injection Delta*B.

    The input matrix is unconstrained, starts at I, and the recurrent state
    starts at zero. Thus one loop exactly recovers the pretrained core input.
    """
    def __init__(self, hidden, retention):
        super().__init__()
        self.retention_init = retention
        self.log_rate = nn.Parameter(torch.empty(hidden))
        self.log_step = nn.Parameter(torch.empty(hidden))
        self.input_projection = nn.Linear(hidden, hidden, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.log_rate.fill_(math.log(-math.log(self.retention_init)))
        self.log_step.zero_()
        self.input_projection.weight.copy_(torch.eye(self.log_rate.numel(),
            device=self.input_projection.weight.device, dtype=self.input_projection.weight.dtype))

    def retention(self):
        return (-(self.log_rate.float() + self.log_step.float()).exp()).exp()

    def forward(self, state, prelude):
        injection = self.input_projection(prelude)
        return (self.retention().to(state.dtype) * state +
                self.log_step.float().exp().to(injection.dtype) * injection)


@dataclass
class RecurrentModelOutput(BaseModelOutputWithPast):
    loop_hidden_states: tuple[torch.Tensor, ...] | None = None


class RecurrentModel(Qwen3Model):
    config_class = RecurrentConfig

    def __init__(self, config):
        super().__init__(config)
        self.injection = (DiagonalInjection(config.hidden_size, config.retention_init)
                          if config.baseline == 'huginn' else None)
        first, last = config.loop_layers
        for index, layer in enumerate(self.layers):
            if index >= last:
                layer.self_attn.layer_idx = index + (config.steps - 1) * (last - first)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DiagonalInjection):
            module.reset_parameters()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=None, cache_position=None, inputs_embeds=None,
                output_loop_hidden_states=False, **_: Any):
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
        for layer in self.layers[:first]:
            prelude = layer(prelude, **attention)[0]
        hidden = torch.zeros_like(prelude) if self.config.baseline == 'huginn' else prelude
        outputs = []
        for step in range(self.config.steps):
            if self.injection is not None:
                hidden = self.injection(hidden, prelude)
            for index in range(first, last):
                self.layers[index].self_attn.layer_idx = index + step * (last - first)
                hidden = self.layers[index](hidden, **attention)[0]
            if self.config.baseline == 'ouro':
                hidden = self.norm(hidden)
                if output_loop_hidden_states:
                    outputs.append(hidden)
        for layer in self.layers[last:]:
            hidden = layer(hidden, **attention)[0]
        if self.config.baseline == 'huginn':
            hidden = self.norm(hidden)
        return RecurrentModelOutput(last_hidden_state=hidden,
            past_key_values=past_key_values if use_cache else None,
            loop_hidden_states=tuple(outputs) if output_loop_hidden_states else None)


class RecurrentForCausalLM(Qwen3ForCausalLM):
    config_class = RecurrentConfig

    def __init__(self, config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = RecurrentModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DiagonalInjection):
            module.reset_parameters()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, cache_position=None,
                logits_to_keep=0, **kwargs):
        if labels is None or self.config.baseline != 'ouro':
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                labels=labels, use_cache=use_cache, cache_position=cache_position,
                logits_to_keep=logits_to_keep, **kwargs)
        outputs = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
            cache_position=cache_position, output_loop_hidden_states=True)
        losses, logits = [], None
        for hidden in outputs.loop_hidden_states:
            logits = self.lm_head(hidden)
            losses.append(self.loss_function(logits=logits, labels=labels,
                                             vocab_size=self.config.vocab_size, **kwargs))
        if isinstance(logits_to_keep, int) and logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return CausalLMOutputWithPast(loss=torch.stack(losses).mean(), logits=logits,
                                     past_key_values=outputs.past_key_values)


AutoConfig.register(RecurrentConfig.model_type, RecurrentConfig)
AutoModelForCausalLM.register(RecurrentConfig, RecurrentForCausalLM)


def build_baseline(name, attention, options, dtype):
    unknown = set(options) - {'baseline', 'steps', 'loop_layers', 'retention_init'}
    if unknown:
        raise ValueError(f'Unknown recurrent-baseline settings: {sorted(unknown)}')
    settings = AutoConfig.from_pretrained(name).to_dict()
    settings.pop('model_type', None)
    config = RecurrentConfig(**(settings | dict(options)))
    return RecurrentForCausalLM.from_pretrained(name, config=config,
        torch_dtype=dtype, attn_implementation=attention)
