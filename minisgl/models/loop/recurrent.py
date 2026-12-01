"""Inference for the paper-aligned Huginn/Ouro HF recurrent checkpoints."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from minisgl.layers import BaseOP
from minisgl.layers.base import StateLessOP
from .common import LoopModel, layers, run


class HFRMSNorm(BaseOP):
    """Keep HF's BF16 cast before its learned scale multiplication."""

    def __init__(self, hidden, eps):
        self.weight = torch.empty(hidden)
        self.eps = eps

    def forward(self, value):
        dtype = value.dtype
        value = value.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * value.to(dtype)

    def forward_inplace(self, value):
        value.copy_(self.forward(value))


class HFResidualRMSNorm(HFRMSNorm):
    """Round the residual addition to BF16 before the FP32 RMS reduction."""

    def forward(self, value, residual=None):
        residual = value if residual is None else value + residual
        return super().forward(residual), residual


def hf_silu_and_mul(value):
    # HF materializes silu(gate) in BF16 before multiplying by up.
    gate, up = value.chunk(2, dim=-1)
    return F.silu(gate) * up


class HFProjection(BaseOP):
    """Keep the native Q/K/V and gate/up GEMM output widths."""

    def __init__(self, merged, sizes):
        self.weight, self.bias = merged.weight, merged.bias
        self._sizes = tuple(sizes)

    def forward(self, value):
        weights = self.weight.split(self._sizes)
        biases = [None] * len(weights) if self.bias is None else self.bias.split(self._sizes)
        return torch.cat([F.linear(value, weight, bias) for weight, bias in zip(weights, biases)], dim=-1)


class HFRotary(StateLessOP):
    """HF casts cosine/sine before two BF16 products and their BF16 sum."""

    def __init__(self, original):
        self._cache = original._cos_sin_cache
        self._head_dim = original.head_size

    def forward(self, positions, query, key):
        cos, sin = self._cache[positions].chunk(2, dim=-1)
        cos = torch.cat((cos, cos), dim=-1).to(query.dtype).unsqueeze(1)
        sin = torch.cat((sin, sin), dim=-1).to(query.dtype).unsqueeze(1)

        def apply(value):
            heads = value.view(value.shape[0], -1, self._head_dim)
            first, second = heads.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            return (heads * cos + rotated * sin).reshape_as(value)

        # KV storage requires K and V to retain the shared QKV row stride.
        # Preserve the original views, as the stock in-place rotary does.
        query.copy_(apply(query))
        key.copy_(apply(key))
        return query, key


class Projection(BaseOP):
    """The unsharded dense input projection; each TP rank has the full stream."""

    def __init__(self, hidden):
        self.weight = torch.empty(hidden, hidden)

    def forward(self, value):
        return F.linear(value, self.weight)


class Injection(BaseOP):
    def __init__(self, hidden):
        self.log_rate = torch.empty(hidden)
        self.log_step = torch.empty(hidden)
        self.input_projection = Projection(hidden)

    def after_load(self):
        dtype = self.input_projection.weight.dtype
        self._retention = (-(self.log_rate.float() + self.log_step.float()).exp()).exp().to(dtype)
        self._step = self.log_step.float().exp().to(dtype)

    def forward(self, state, prelude):
        return self._retention * state + self._step * self.input_projection.forward(prelude)


def core(layers_, value, step):
    # Fused norms update the residual stream in place. Preserve the caller's input.
    value, residual = value.clone(), None
    for layer in layers_:
        value, residual = layer.forward(value, residual, slot=step)
    return value if residual is None else value + residual


class Model(LoopModel):
    def __init__(self, config):
        loop = config.loop
        self._baseline = loop['baseline']
        self._steps = loop['steps']
        self._first, self._last = loop['loop_layers']
        super().__init__(config, layers(config, self._first, self._last, self._steps))
        if self._baseline == 'huginn':
            self.model.injection = Injection(config.hidden_size)
        # FP16 has enough mantissa precision to use MiniSGL's fused Qwen3
        # operators. The production candidate is checked against an independent
        # FP32 oracle; FP32/BF16 retain the HF-rounding diagnostic path below.
        self._use_fused_ops = torch.get_default_dtype() == torch.float16
        if self._use_fused_ops:
            return
        # Recurrent feedback amplifies omitted intermediate BF16 rounding in
        # fused norm/activation kernels. Match the native HF operation order
        # in this adapter; the original LoopRes serving path stays independent.
        self.model.norm = HFResidualRMSNorm(config.hidden_size, config.rms_norm_eps)
        for layer in self.model.layers.op_list:
            layer.input_layernorm = HFResidualRMSNorm(config.hidden_size, config.rms_norm_eps)
            layer.post_attention_layernorm = HFResidualRMSNorm(config.hidden_size, config.rms_norm_eps)
            attention = layer.self_attn
            attention.q_norm = HFRMSNorm(config.head_dim, config.rms_norm_eps)
            attention.k_norm = HFRMSNorm(config.head_dim, config.rms_norm_eps)
            first_slot = layer._attn[0]
            attention.qkv_proj = HFProjection(attention.qkv_proj,
                (first_slot.qo_attn_dim, first_slot.kv_attn_dim, first_slot.kv_attn_dim))
            for slot in layer._attn:
                slot.q_norm, slot.k_norm = attention.q_norm, attention.k_norm
                slot.rotary = HFRotary(slot.rotary)
            width = layer.mlp.gate_up_proj.weight.shape[0] // 2
            layer.mlp.gate_up_proj = HFProjection(layer.mlp.gate_up_proj, (width, width))
            if config.hidden_act == 'silu':
                layer.mlp.act_fn = hf_silu_and_mul

    def after_load(self):
        if self._baseline == 'huginn':
            self.model.injection.after_load()

    def hidden(self, input_ids):
        stack = self.model.layers.op_list
        prelude = run(stack[:self._first], self.model.embed_tokens.forward(input_ids))
        state = torch.zeros_like(prelude) if self._baseline == 'huginn' else prelude
        for step in range(self._steps):
            if self._baseline == 'huginn':
                state = self.model.injection.forward(state, prelude)
            state = core(stack[self._first:self._last], state, step)
            if self._baseline == 'ouro':
                state = self.normed(state)
        state = run(stack[self._last:], state)
        return self.normed(state) if self._baseline == 'huginn' else state
