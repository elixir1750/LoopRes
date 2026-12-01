import copy
import math
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, DynamicCache

from loopres.baselines import DiagonalInjection, RecurrentConfig, RecurrentForCausalLM, build_baseline
from scripts.train import TrainModel
from tests.fakes import tiny_lm


def config(kind, steps=None, **overrides):
    return RecurrentConfig(vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        tie_word_embeddings=True, sliding_window=None, attn_implementation='eager',
        baseline=kind, steps=steps or (3 if kind == 'huginn' else 2),
        loop_layers=[1, 5] if kind == 'huginn' else [0, 6], **overrides)


class BaselineTests(unittest.TestCase):
    def test_paper_depths_and_reject_partial_ouro(self):
        self.assertEqual(RecurrentConfig(num_hidden_layers=28).effective_layers, 56)
        self.assertEqual(RecurrentConfig(num_hidden_layers=28, baseline='ouro', steps=2,
                                         loop_layers=[0, 28]).effective_layers, 56)
        with self.assertRaises(ValueError):
            RecurrentConfig(baseline='ouro')

    def test_huginn_base_load_is_identity_for_one_loop(self):
        base = tiny_lm(layers=6)
        ids = torch.randint(0, 97, (2, 9))
        with tempfile.TemporaryDirectory() as directory:
            base.save_pretrained(directory)
            loaded = RecurrentForCausalLM.from_pretrained(directory, config=config('huginn', 1)).eval()
        injection = loaded.model.injection
        torch.testing.assert_close(injection.retention(), torch.full((32,), math.sqrt(.2)))
        torch.testing.assert_close(injection.input_projection.weight, torch.eye(32), rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(loaded(ids, use_cache=False).logits, base(ids, use_cache=False).logits,
                                       rtol=1e-6, atol=1e-6)

    def test_build_merges_loop_options_before_validating_base_config(self):
        with tempfile.TemporaryDirectory() as directory:
            tiny_lm(layers=6).save_pretrained(directory)
            for kind in ('huginn', 'ouro'):
                options = dict(baseline=kind, steps=3 if kind == 'huginn' else 2,
                               loop_layers=[1, 5] if kind == 'huginn' else [0, 6])
                loaded = build_baseline(directory, 'eager', options, torch.float32)
                self.assertEqual(loaded.config.baseline, kind)
                self.assertEqual(loaded.config.effective_layers, 14 if kind == 'huginn' else 12)
            with self.assertRaises(ValueError):
                build_baseline(directory, 'eager', dict(baseline='ouro', steps=0, loop_layers=[0, 6]), torch.float32)

    def test_parcae_learned_time_scale_controls_retention_and_injection(self):
        adapter = DiagonalInjection(4, math.sqrt(.2))
        with torch.no_grad():
            adapter.log_step.fill_(math.log(2.))
        torch.testing.assert_close(adapter.retention(), torch.full((4,), .2))
        torch.testing.assert_close(adapter(torch.ones(1, 4), torch.ones(1, 4)), torch.full((1, 4), 2.2))

    def test_cached_decode_and_native_generate(self):
        ids = torch.randint(0, 97, (1, 9))
        for kind in ('huginn', 'ouro'):
            with self.subTest(kind=kind), torch.no_grad():
                model = RecurrentForCausalLM(config(kind)).eval()
                expected = model(ids, use_cache=False).logits
                cache = DynamicCache()
                pieces = [model(ids[:, :4], past_key_values=cache, use_cache=True).logits]
                for position in range(4, 9):
                    pieces.append(model(ids[:, position:position + 1], past_key_values=cache, use_cache=True).logits)
                torch.testing.assert_close(torch.cat(pieces, 1), expected, rtol=1e-4, atol=1e-4)
                self.assertEqual(len(cache.key_cache), model.config.effective_layers)
                self.assertTrue(all(key.shape[-2] == 9 for key in cache.key_cache))
                full = ids
                for _ in range(4):
                    full = torch.cat((full, model(full, use_cache=False).logits[:, -1:].argmax(-1)), 1)
                actual = model.generate(ids, do_sample=False, max_new_tokens=4)
                self.assertEqual(actual.tolist(), full.tolist())

    def test_ouro_uniform_loop_ce_is_not_final_loop_ce(self):
        model = RecurrentForCausalLM(config('ouro')).eval()
        ids = torch.randint(0, 97, (1, 9))
        labels = torch.full_like(ids, -100)
        labels[:, 2:8] = ids[:, 3:9]
        batch = dict(input_ids=ids, position_ids=torch.arange(9)[None], labels=labels)
        with torch.no_grad():
            outputs = model.model(ids, use_cache=False, output_loop_hidden_states=True)
            self.assertEqual(len(outputs.loop_hidden_states), 2)
            losses = [F.cross_entropy(model.lm_head(hidden)[labels != -100].float(),
                      labels[labels != -100], reduction='none') for hidden in outputs.loop_hidden_states]
            actual = TrainModel(model)(batch)
            torch.testing.assert_close(actual, torch.stack(losses).mean(0))
            self.assertFalse(torch.equal(actual, losses[-1]))
            hf = model(ids, labels=ids, use_cache=False)
            expected = [F.cross_entropy(model.lm_head(hidden)[:, :-1].flatten(0, 1).float(),
                        ids[:, 1:].flatten(), reduction='mean') for hidden in outputs.loop_hidden_states]
            torch.testing.assert_close(hf.loss, torch.stack(expected).mean())

    def test_gradient_checkpoint_recompute_matches_plain_gradients(self):
        batch = dict(input_ids=torch.randint(0, 97, (1, 9)),
                     position_ids=torch.arange(9)[None], labels=torch.randint(0, 97, (1, 9)))
        for kind in ('huginn', 'ouro'):
            with self.subTest(kind=kind):
                plain = RecurrentForCausalLM(config(kind)).train()
                checked = copy.deepcopy(plain)
                checked.gradient_checkpointing_enable({'use_reentrant': False})
                a, b = TrainModel(plain)(batch), TrainModel(checked)(batch)
                torch.testing.assert_close(a, b)
                a.sum().backward(); b.sum().backward()
                left = dict(plain.named_parameters())
                for name, parameter in checked.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    torch.testing.assert_close(parameter.grad, left[name].grad, rtol=1e-4, atol=1e-5)

    def test_registered_checkpoint_round_trip(self):
        ids = torch.randint(0, 97, (1, 9))
        for kind in ('huginn', 'ouro'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                model = RecurrentForCausalLM(config(kind)).eval()
                model.save_pretrained(directory)
                restored = AutoModelForCausalLM.from_pretrained(directory, attn_implementation='eager').eval()
                self.assertIsInstance(restored, RecurrentForCausalLM)
                self.assertEqual(restored.config.baseline, kind)
                self.assertIs(restored.lm_head.weight, restored.model.embed_tokens.weight)
                for name, tensor in model.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
                with torch.no_grad():
                    torch.testing.assert_close(restored(ids).logits, model(ids).logits)


if __name__ == '__main__':
    unittest.main()
