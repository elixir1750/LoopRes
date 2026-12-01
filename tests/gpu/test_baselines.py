import unittest

import torch

from loopres.baselines import RecurrentForCausalLM
from tests.test_baselines import config
from scripts.train import TrainModel


class BaselineGPU(unittest.TestCase):
    def test_varlen_packing_and_checkpointed_backward(self):
        for kind in ('huginn', 'ouro'):
            with self.subTest(kind=kind):
                settings = config(kind)
                settings._attn_implementation = 'flash_attention_2'
                model = RecurrentForCausalLM(settings).to('cuda', torch.bfloat16).eval()
                documents = [torch.randint(0, 97, (1, n), device='cuda') for n in (7, 12, 5)]
                ids = torch.cat(documents, 1)
                positions = torch.cat([torch.arange(d.shape[1], device='cuda') for d in documents])[None]
                with torch.no_grad():
                    packed = model.model(ids, position_ids=positions, use_cache=False).last_hidden_state
                    separate = [model.model(document, use_cache=False).last_hidden_state for document in documents]
                torch.testing.assert_close(packed, torch.cat(separate, 1), atol=2e-2, rtol=2e-2)
                model.train().gradient_checkpointing_enable({'use_reentrant': False})
                labels = torch.randint(0, 97, ids.shape, device='cuda')
                loss = TrainModel(model)(dict(input_ids=ids, position_ids=positions, labels=labels)).mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)


if __name__ == '__main__':
    unittest.main()
