"""Compare a retrofit and its pretrained backbone on the same first packed batch.

Run on eight compute GPUs with torchrun before the separate fresh training
process. This forward-only check does not consume any training optimizer step.
"""
import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from loopres.data import Dataset, pack, collate
from loopres.model import build
from scripts.train import TrainModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    try:
        data = Dataset(Path(config['data']['train']))
        samples = pack(data.lengths, config['data']['sample_length'], config['training']['seed'])
        if len(samples) < world:
            raise ValueError('Dataset cannot supply the first full global batch')
        batch = {name: value.cuda() for name, value in collate(data, [samples[rank]]).items()}
        options = config['model']
        base = {key: options[key] for key in ('name', 'attn_implementation')}
        scores = {}
        for label, model_config in (('base', base), ('retrofit', options)):
            torch.manual_seed(config['training']['seed'])
            model = build(model_config, torch.bfloat16).cuda().eval()
            with torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
                ce = TrainModel(model)(batch)
            totals = torch.stack((ce.double().sum(), ce.new_tensor(len(ce), dtype=torch.float64)))
            dist.all_reduce(totals)
            loss = (totals[0] / totals[1]).item()
            if not 0 < loss < 100:
                raise FloatingPointError(f'{label} initial CE is invalid: {loss}')
            scores[label] = loss
            del model, ce
            gc.collect(); torch.cuda.empty_cache()
        passed = scores['retrofit'] < max(20., 4 * scores['base'])
        record = dict(world_size=world, sample_length=config['data']['sample_length'],
                      baseline=options['baseline'], seed=config['training']['seed'],
                      first_packed_batch=True, token_weighted_ce=scores,
                      retrofit_to_base_ratio=scores['retrofit'] / scores['base'],
                      criterion='positive finite loss; retrofit < max(20, 4*base)', passed=passed)
        if rank == 0:
            args.output.write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps(record), flush=True)
        if not passed:
            raise FloatingPointError('Retrofit initial loss exceeds the stated explosion guard')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
