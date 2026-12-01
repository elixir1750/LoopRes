import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

import torch
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from scripts.serve_hf import SeededSampling, HFEngine, Batcher, handler
from scripts.eval import Servers
from tests.fakes import tiny_lm, tiny_loopres
from tests.test_baselines import config
from loopres.baselines import RecurrentForCausalLM
from tests.test_eval import tiny_tokenizer


class NativeServingTests(unittest.TestCase):
    def test_sampling_matches_hf_transforms_and_row_rng_does_not_depend_on_neighbours(self):
        settings = dict(temperature=.6, top_p=.95, top_k=20)
        scores = torch.randn(2, 97)
        ids = torch.ones(2, 4, dtype=torch.long)
        sampler = SeededSampling([42, 99], settings)
        single = SeededSampling([42], settings)
        generators = [torch.Generator().manual_seed(seed) for seed in (42, 99)]
        for _ in range(4):
            logits = TemperatureLogitsWarper(.6)(ids, scores)
            logits = TopKLogitsWarper(20)(ids, logits)
            logits = TopPLogitsWarper(.95)(ids, logits)
            expected = torch.cat([torch.multinomial(row.softmax(-1), 1, generator=rng)
                                  for row, rng in zip(logits, generators)])
            actual = sampler(ids, scores).argmax(-1)
            self.assertEqual(actual.tolist(), expected.tolist())
            self.assertEqual(single(ids[:1], scores[:1]).argmax(-1).item(), actual[0].item())

    def test_greedy_left_padding_matches_individual_generations_all_architectures(self):
        evaluation = dict(sampling=dict(temperature=0., top_p=.95, top_k=20), max_new_tokens=4)
        tokenizer = tiny_tokenizer()
        models = [tiny_lm(), tiny_loopres(), *[RecurrentForCausalLM(config(k)).eval() for k in ('huginn', 'ouro')]]
        prompts = [[5, 6, 7], [9, 10, 11, 12, 13]]
        for model in models:
            with self.subTest(model=type(model).__name__, baseline=getattr(model.config, 'baseline', None)):
                engine = HFEngine(model, tokenizer, evaluation)
                batch = engine.generate(prompts, [1, 2])
                self.assertEqual(batch, [engine.generate([prompt], [seed])[0]
                                         for prompt, seed in zip(prompts, (1, 2))])

    def test_http_transport_is_consumed_by_unmodified_official_servers(self):
        tokenizer = tiny_tokenizer()
        engine = HFEngine(tiny_lm(), tokenizer,
                          dict(sampling=dict(temperature=.6, top_p=.95, top_k=20), max_new_tokens=3))
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(Batcher(engine, 2), Path('/fake/checkpoint')))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                url = f'http://127.0.0.1:{server.server_port}'
                client = Servers([url], tokenizer, Path(directory) / 'replies.jsonl', seed=42)
                replies = client.generate([[4, 5], [6, 7, 8]])
                self.assertEqual(len(replies), 2)
                self.assertTrue(all(len(reply) <= 3 for reply in replies))
                self.assertEqual(client.generate([[4, 5], [6, 7, 8]]), replies)
                client.pool.shutdown()
        finally:
            server.shutdown(); server.server_close()


if __name__ == '__main__':
    unittest.main()
