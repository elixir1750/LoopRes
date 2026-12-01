import math
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from loopres.ordered_gate import OrderedGate, OrderedGateConfig, OrderedGateForCausalLM


def config(**kwargs):
    options = dict(steps=3, loop_layers=(1, 3), gate_chunks=16,
                   num_hidden_layers=4, hidden_size=128, intermediate_size=256,
                   num_attention_heads=2, num_key_value_heads=1, head_dim=64,
                   vocab_size=97, max_position_embeddings=512, rope_theta=10000.,
                   rms_norm_eps=1e-6, tie_word_embeddings=False,
                   bos_token_id=1, eos_token_id=2, pad_token_id=3, attention_dropout=0.)
    options.update(kwargs)
    result = OrderedGateConfig(**options)
    result._attn_implementation = 'eager'
    return result


class OrderedGateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def test_initial_profile_beta_and_recurrence(self):
        gate = OrderedGate(config())
        values = [torch.randn(2, 7, 128) for _ in range(3)]
        state, p, beta, r1 = gate(*values)
        denominator = 15 + math.exp(.25)
        expected = p.new_tensor([(15-c+math.exp(.25))/denominator for c in range(16)]).expand_as(p)
        torch.testing.assert_close(p, expected)
        self.assertEqual(gate.p_projection.weight.shape, (16, 384))
        self.assertTrue(torch.equal(gate.p_projection.weight, torch.zeros_like(gate.p_projection.weight)))
        self.assertTrue(torch.equal(gate.p_projection.bias, p.new_tensor([0.]*15 + [.25])))
        self.assertTrue(torch.equal(p[..., 0], torch.ones_like(p[..., 0])))
        self.assertTrue(torch.equal(beta, torch.full_like(beta, .5)))
        self.assertTrue(torch.equal(state, values[2]))
        _, _, _, r2 = gate(*values, r1)
        _, _, _, r3 = gate(*values, r2)
        torch.testing.assert_close(r2, p + .5*p*(1-p))
        torch.testing.assert_close(r3, p + .5*r2*(1-p))
        self.assertEqual(r3[0,0,0].item(), 1.)
        self.assertAlmostEqual(r3[0,0,-1].item(), .1318956798, places=6)

    def test_monotonic_and_content_dependent_after_weight_change(self):
        gate = OrderedGate(config())
        with torch.no_grad():
            gate.p_projection.weight.normal_(std=.03)
            gate.beta_projection.weight.normal_(std=.02)
        values = [torch.randn(2,7,128) for _ in range(3)]
        retained = None
        for _ in range(5):
            _, p, beta, retained = gate(*values, retained)
            self.assertTrue((p[..., :-1] >= p[..., 1:]).all())
            self.assertTrue((retained[..., :-1] >= retained[..., 1:]).all())
            self.assertTrue(torch.equal(p[..., 0], torch.ones_like(p[..., 0])))
            self.assertTrue(torch.equal(retained[..., 0], torch.ones_like(retained[..., 0])))
            self.assertTrue(((p[..., 1:]>0) & (p[..., 1:]<1)).all())
        self.assertGreater(p.std(dim=1).sum().item(), 0)
        self.assertGreater(beta.std().item(), 0)

    def test_first_gate_and_every_parameter_receive_gradient(self):
        gate = OrderedGate(config())
        prelude = torch.randn(2,7,128)
        first = torch.randn_like(prelude)
        state, _, _, r1 = gate(prelude, prelude, first)
        r1.retain_grad()
        for _ in range(2):
            candidate = torch.randn_like(state)
            state, _, _, retained = gate(prelude, state, candidate, r1 if _ == 0 else retained)
        state.square().mean().backward()
        self.assertIsNotNone(r1.grad)
        self.assertTrue(torch.equal(r1.grad[..., 0], torch.zeros_like(r1.grad[..., 0])))
        self.assertGreater(r1.grad[..., 1:].abs().sum().item(), 0)
        for name, parameter in gate.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_first_chunk_stays_locked_with_arbitrary_content_and_beta(self):
        prelude = torch.randn(2, 7, 128)
        first = torch.randn_like(prelude)
        for beta_init in (.01, .5, .99):
            gate = OrderedGate(config(beta_init=beta_init))
            with torch.no_grad():
                gate.p_projection.weight.normal_(std=.03)
                gate.beta_projection.weight.normal_(std=.02)
            state, _, _, retained = gate(prelude, prelude, first)
            for _ in range(4):
                state, p, _, retained = gate(prelude, state, torch.randn_like(state), retained)
                self.assertTrue(torch.equal(p[..., 0], torch.ones_like(p[..., 0])))
                self.assertTrue(torch.equal(retained[..., 0], torch.ones_like(retained[..., 0])))
                self.assertTrue(torch.equal(state[..., :8], first[..., :8]))

    def test_no_decay_and_no_accumulation_are_distinct(self):
        values = [torch.randn(1,3,128) for _ in range(3)]
        for mode, factor in [('fixed_zero',0.), ('fixed_one',1.)]:
            gate = OrderedGate(config(beta_mode=mode))
            _, p, beta, r1 = gate(*values)
            _, _, _, r2 = gate(*values, r1)
            torch.testing.assert_close(r2, p + factor*r1*(1-p))
            self.assertTrue(torch.equal(beta, torch.full_like(beta, factor)))

    def test_fp32_gate_parameters_survive_dtype_conversion_without_rounding(self):
        gate = OrderedGate(config())
        before = {key: value.clone() for key,value in gate.state_dict().items()}
        for dtype in (torch.float16,torch.bfloat16):
            gate.to(dtype=dtype)
            for key,value in gate.state_dict().items():
                self.assertEqual(value.dtype,torch.float32)
                self.assertTrue(torch.equal(value,before[key]),key)
            values=[torch.randn(2,3,128).to(dtype) for _ in range(3)]
            with torch.autocast('cpu',dtype=torch.bfloat16):
                _,p,beta,r=gate(*values)
            self.assertEqual(p.dtype,torch.float32)
            self.assertEqual(beta.dtype,torch.float32)
            self.assertEqual(r.dtype,torch.float32)

    def test_k1_matches_base_exactly(self):
        model=OrderedGateForCausalLM(config(steps=1)).eval()
        base=Qwen3ForCausalLM(model.config).eval()
        base.load_state_dict({key:value for key,value in model.state_dict().items() if '.gate.' not in key})
        ids=torch.randint(4,97,(2,9))
        with torch.no_grad():
            self.assertTrue(torch.equal(model(ids,use_cache=False).logits,base(ids,use_cache=False).logits))

    def test_cached_decode_and_native_generate(self):
        model=OrderedGateForCausalLM(config()).eval()
        ids=torch.randint(4,97,(1,9))
        with torch.no_grad():
            full=model(ids,use_cache=False).logits[:,-1]
            prefix=model(ids[:,:-1],use_cache=True)
            cached=model(ids[:,-1:],past_key_values=prefix.past_key_values,use_cache=True).logits[:,-1]
            torch.testing.assert_close(full,cached,atol=2e-6,rtol=2e-5)
            model.generation_config.eos_token_id=None
            result=model.generate(ids,max_new_tokens=3,do_sample=False)
            self.assertEqual(result.shape,(1,12))

    def test_save_load_preserves_gate_and_outputs(self):
        model=OrderedGateForCausalLM(config()).eval()
        ids=torch.randint(4,97,(1,9))
        with torch.no_grad():
            model.model.gate.p_projection.weight.normal_(std=.01)
            model.model.gate.beta_projection.weight.normal_(std=.01)
            expected=model(ids,use_cache=False).logits
            with tempfile.TemporaryDirectory() as tmp:
                model.save_pretrained(tmp)
                restored=AutoModelForCausalLM.from_pretrained(tmp, attn_implementation='eager').eval()
                self.assertIsInstance(restored,OrderedGateForCausalLM)
                self.assertEqual(restored.config.gate_layout, 'inclusive_locked_first')
                self.assertEqual(restored.config.p_bias_init_last, .25)
                self.assertEqual(restored.model.gate.p_projection.out_features, 16)
                self.assertTrue(torch.equal(expected,restored(ids,use_cache=False).logits))

    def test_ablation_initialization_and_validation(self):
        for kind in ('ordered','unordered','scalar'):
            gate=OrderedGate(config(gate_type=kind,beta_mode='global_scalar'))
            _,p,beta,_=gate(*[torch.randn(1,2,128) for _ in range(3)])
            bias=gate.p_projection.bias
            torch.testing.assert_close(bias, bias.new_tensor([0.]*(len(bias)-1)+[.25]))
            if kind == 'ordered':
                target=p.new_tensor([(15-c+math.exp(.25))/(15+math.exp(.25)) for c in range(16)])
            elif kind == 'unordered':
                target=p.new_tensor([.5]*15+[1/(1+math.exp(-.25))])
            else:
                target=p.new_full((16,),1/(1+math.exp(-.25)))
            torch.testing.assert_close(p[0,0],target)
            self.assertTrue(torch.equal(beta,torch.full_like(beta,.5)))
        for options in [dict(beta_mode='unknown'),dict(p_bias_init_last=float('nan')),
                        dict(p_bias_init_last=float('inf')),dict(gate_layout='exclusive'),
                        dict(p_init_first=.95),dict(p_init_last=.75),dict(gate_chunks=3)]:
            with self.assertRaises(ValueError):config(**options)

if __name__=='__main__':
    unittest.main()
