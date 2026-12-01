"""One-GPU synthetic checkpoint rotation, interrupted save recovery and resume checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models
import yaml

from loopres.data import write_dataset
from tests.fakes import tiny_lm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = args.output / 'tiny-base'
    tiny_lm(layers=6).save_pretrained(base)
    vocabulary = {f't{i}': i for i in range(97) if i != 2}
    vocabulary['<|im_end|>'] = 2
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocabulary, unk_token='t0')),
        pad_token='t0', eos_token='t1', additional_special_tokens=['<|im_end|>'])
    tokenizer.save_pretrained(base)
    data = args.output / 'synthetic-data'
    rng = np.random.default_rng(42)
    write_dataset(data, [(rng.integers(4, 97, size=24).tolist(), 4) for _ in range(64)],
                  dict(synthetic_test_only=True))
    records = []
    for kind in ('huginn', 'ouro'):
        training_output = args.output / kind
        settings = dict(model=dict(name=str(base), attn_implementation='flash_attention_2', baseline=kind,
            steps=3 if kind == 'huginn' else 2, loop_layers=[1, 5] if kind == 'huginn' else [0, 6]),
            data=dict(train=str(data), sample_length=64), training=dict(run_name=kind, output_dir=str(training_output),
            report_to='none', seed=42, epochs=1, max_steps=6, save_steps=2, save_total_limit=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=4, learning_rate=3e-5, adam_beta1=.9, adam_beta2=.95,
            weight_decay=.01, max_grad_norm=1., warmup_ratio=.03, lr_scheduler_type='cosine_with_min_lr',
            lr_scheduler_kwargs=dict(min_lr_rate=.1), gradient_checkpointing=True))
        config = args.output / (kind + '.yaml')
        config.write_text(yaml.safe_dump(settings, sort_keys=False))
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1',
                   '-m', 'scripts.train', '--config', str(config)]
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1',
            '-m', 'scripts.check_initial_loss', '--config', str(config), '--output',
            str(args.output / (kind + '-initial-loss.json'))], check=True)
        initial = json.loads((args.output / (kind + '-initial-loss.json')).read_text())
        assert initial['passed'] and initial['world_size'] == 1
        subprocess.run(command + ['--stop-after', '2'], check=True)
        first = json.loads((training_output / 'checkpoint-2/trainer.json').read_text())
        assert first['step'] == 2
        interrupted = training_output / '.checkpoint-4.pending'
        interrupted.mkdir(); (interrupted / 'partial').write_text('simulated failed save')
        subprocess.run(command + ['--resume', '--stop-after', '4'], check=True)
        assert sorted(p.name for p in training_output.glob('checkpoint-*')) == ['checkpoint-4']
        assert not interrupted.exists()
        subprocess.run(command + ['--resume'], check=True)
        assert sorted(p.name for p in training_output.glob('checkpoint-*')) == ['checkpoint-6']
        rows = [json.loads(line) for line in (training_output / 'train-metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in rows] == [1, 2, 3, 4, 5, 6]
        runtime = json.loads((training_output / 'runtime-summary.json').read_text())
        assert runtime['completed_steps'] == runtime['schedule_steps'] == 6
        assert runtime['updates_this_process'] == 2
        assert all(torch.isfinite(torch.tensor(value)) for row in rows for value in row.values())
        model = AutoModelForCausalLM.from_pretrained(training_output / 'checkpoint-6',
            torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2').cuda().eval()
        with torch.no_grad():
            reply = model.generate(torch.tensor([[4, 5, 6]], device='cuda'), do_sample=False, max_new_tokens=3)
        assert reply.shape[1] > 3
        records.append(dict(baseline=kind, synthetic_only=True, world_size=1, optimizer_steps=6,
            initial_loss_guard=True, stop_after_save_resume=True, retained_checkpoints=[6], atomic_publication=True, interrupted_save_recovery=True, old_deleted_after_complete_new=True, finite_metrics=True, checkpoint_reload_generate=True, runtime=runtime))
        del model
        torch.cuda.empty_cache()
    (args.output / 'summary.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
