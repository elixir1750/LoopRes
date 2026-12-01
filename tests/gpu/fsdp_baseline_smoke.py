"""One-rank FSDP2 API/save/load/generate check; real eight-rank smoke is separate."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM

from loopres.baselines import RecurrentForCausalLM
from scripts.train import TrainModel, parameter_groups, save_state
from tests.test_baselines import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dist.init_process_group('nccl')
    torch.cuda.set_device(0)
    records = []
    try:
        for kind in ('huginn', 'ouro'):
            settings = config(kind)
            settings._attn_implementation = 'flash_attention_2'
            model = RecurrentForCausalLM(settings).cuda().train()
            model.gradient_checkpointing_enable({'use_reentrant': False})
            network = TrainModel(model)
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            for layer in model.model.layers:
                fully_shard(layer, mp_policy=policy, reshard_after_forward=False)
            fully_shard(network, mp_policy=policy, reshard_after_forward=False)
            optimizer = torch.optim.AdamW(parameter_groups(network, .01), lr=3e-5)
            ids = torch.randint(0, 97, (1, 24), device='cuda')
            positions = torch.cat([torch.arange(n, device='cuda') for n in (7, 12, 5)])[None]
            batch = dict(input_ids=ids, labels=ids.clone(), position_ids=positions)
            with torch.autocast('cuda', torch.bfloat16):
                loss = network(batch).mean()
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            assert torch.isfinite(norm)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            full = get_model_state_dict(network, options=StateDictOptions(full_state_dict=True))
            copy = AutoModelForCausalLM.from_config(model.config, torch_dtype=torch.float32)
            copy.load_state_dict({name.removeprefix('model.'): value.cpu() for name, value in full.items()})
            target = args.output / kind
            copy.to(torch.bfloat16).save_pretrained(target)
            save_state(target, network, optimizer, dict(step=1, alignment=dict(world=1)), 0, True)
            restored = AutoModelForCausalLM.from_pretrained(target, torch_dtype='auto',
                attn_implementation='flash_attention_2').cuda().eval()
            with torch.no_grad():
                generated = restored.generate(ids[:, :4], max_new_tokens=3, do_sample=False)
            assert generated.shape == (1, 7)
            records.append(dict(baseline=kind, world_size=1, optimizer_updates=1, loss=loss.item(),
                                grad_norm=norm.item(), checkpoint_reload_generate=True))
            print(json.dumps(records[-1]), flush=True)
        (args.output / 'summary.json').write_text(json.dumps(records, indent=2) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
