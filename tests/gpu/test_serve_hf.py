import unittest

import torch

from scripts.serve_hf import HFEngine
from tests.fakes import tiny_lm, tiny_loopres
from tests.test_eval import tiny_tokenizer
from tests.test_baselines import config
from loopres.baselines import RecurrentForCausalLM


class NativeServingGPU(unittest.TestCase):
    def test_fa2_left_padded_cache_generation(self):
        tokenizer = tiny_tokenizer()
        evaluation = dict(sampling=dict(temperature=0., top_p=.95, top_k=20), max_new_tokens=4)
        models = [tiny_lm('flash_attention_2'), tiny_loopres('flash_attention_2')]
        for kind in ('huginn', 'ouro'):
            settings = config(kind)
            settings._attn_implementation = 'flash_attention_2'
            models.append(RecurrentForCausalLM(settings).eval())
        prompts = [[5, 6, 7], [9, 10, 11, 12, 13]]
        for model in models:
            with self.subTest(model=type(model).__name__, baseline=getattr(model.config, 'baseline', None)):
                engine = HFEngine(model.to('cuda', torch.bfloat16), tokenizer, evaluation)
                actual = engine.generate(prompts, [1, 2])
                expected = [engine.generate([prompt], [seed])[0]
                            for prompt, seed in zip(prompts, (1, 2))]
                self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
