"""FP16 Qwen3 core with an FP32 ordered gate at core boundaries."""
import torch
from torch.nn import functional as F

from minisgl.layers import BaseOP
from .common import run
from .recurrent import Model as RecurrentModel, core


class Linear(BaseOP):
    def __init__(self, inputs, outputs):
        self.weight = torch.empty(outputs, inputs, dtype=torch.float32)
        self.bias = torch.empty(outputs, dtype=torch.float32)

    def forward(self, value):
        return F.linear(value, self.weight, self.bias)


class Gate(BaseOP):
    def __init__(self, config):
        loop = config.loop
        self._chunks, self._hidden = loop['gate_chunks'], config.hidden_size
        self._eps, self._kind = config.rms_norm_eps, loop['gate_type']
        self._beta_mode = loop['beta_mode']
        if loop['gate_layout'] != 'inclusive_locked_first':
            raise ValueError('Expected the inclusive_locked_first gate layout')
        size = 1 if self._kind == 'scalar' else self._chunks
        self.p_projection = Linear(3 * self._hidden, size)
        if self._beta_mode == 'token_dynamic':
            self.beta_projection = Linear(3 * self._hidden, 1)
        elif self._beta_mode == 'global_scalar':
            self.beta_logit = torch.empty(1, dtype=torch.float32)

    def forward(self, prelude, previous, candidate, r_previous):
        def norm(value):
            value = value.float()
            return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self._eps)
        with torch.autocast(device_type=candidate.device.type, enabled=False):
            inputs = torch.cat((norm(prelude), norm(previous), norm(candidate)), dim=-1)
            logits = self.p_projection.forward(inputs)
            if self._kind == 'ordered':
                mass = logits.softmax(-1)
                tail = mass[..., 1:].flip(-1).cumsum(-1).flip(-1).clamp(0., 1.)
                p = torch.cat((torch.ones_like(mass[..., :1]), tail), dim=-1)
            else:
                p = logits.sigmoid().expand(*logits.shape[:-1], self._chunks)
            if self._beta_mode == 'token_dynamic':
                beta = self.beta_projection.forward(inputs).sigmoid()
            elif self._beta_mode == 'global_scalar':
                beta = self.beta_logit.sigmoid().expand(*inputs.shape[:-1], 1)
            else:
                beta = inputs.new_full((*inputs.shape[:-1], 1), float(self._beta_mode == 'fixed_one'))
            retained = p if r_previous is None else p + beta * r_previous * (1 - p)
            if r_previous is None:
                return candidate, retained
            shape = (*previous.shape[:-1], self._chunks, self._hidden // self._chunks)
            retained_full = retained.unsqueeze(-1)
            state = (retained_full * previous.float().reshape(shape) +
                     (1 - retained_full) * candidate.float().reshape(shape)).reshape_as(candidate).to(candidate.dtype)
            return state, retained


class Model(RecurrentModel):
    def __init__(self, config):
        super().__init__(config)
        self.model.gate = Gate(config)

    def hidden(self, input_ids):
        stack = self.model.layers.op_list
        prelude = run(stack[:self._first], self.model.embed_tokens.forward(input_ids))
        state, retained = prelude, None
        for step in range(self._steps):
            candidate = core(stack[self._first:self._last], state, step)
            state, retained = self.model.gate.forward(prelude, state, candidate, retained)
        return self.normed(run(stack[self._last:], state))
