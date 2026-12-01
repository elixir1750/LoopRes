"""Verify one real model's completed eight-GPU twenty-update smoke on compute."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch
from transformers import AutoModelForCausalLM
import yaml

from loopres.data import chat_prompt, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-output', type=Path, required=True)
    parser.add_argument('--initial-loss', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((args.training_output / 'config.yaml').read_text())
    rows = [json.loads(line) for line in (args.training_output / 'train-metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == list(range(1, 21)), 'Smoke must complete exactly twenty updates'
    for row in rows:
        assert all(math.isfinite(value) for value in row.values()), 'Non-finite metric'
    checkpoint = args.training_output / 'checkpoint-20'
    trainer = json.loads((checkpoint / 'trainer.json').read_text())
    alignment = trainer['alignment']
    assert trainer['step'] == 20 and alignment['world'] == 8
    assert alignment['sample_length'] == 16384 and alignment['per_device_train_batch_size'] == 1
    assert alignment['gradient_accumulation_steps'] == 4 and alignment['seed'] == 42
    initial = json.loads(args.initial_loss.read_text())
    assert initial['passed'] and initial['world_size'] == 8
    assert (checkpoint / 'state/.metadata').is_file()
    assert all((checkpoint / f'state/rng-{rank}.pt').is_file() for rank in range(8))
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2').cuda().eval()
    assert model.config.effective_layers == 56
    tokenizer = load_tokenizer(str(checkpoint))
    prompt = chat_prompt(tokenizer, [{'role': 'user', 'content': 'What is 2 + 3? Give the answer in a box.'}])
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to('cuda')
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=128)[0, inputs.input_ids.shape[1]:]
    reply = tokenizer.decode(tokens, skip_special_tokens=True)
    assert tokens.numel() and reply.strip() and '\ufffd' not in reply
    # Smoke throughput excludes the first two warmup updates and reports save time separately.
    seconds = [row['train/step_seconds'] for row in rows[2:]]
    checkpoint_seconds = sum(row.get('train/checkpoint_seconds', 0.) for row in rows)
    record = dict(passed=True, baseline=model.config.baseline, updates=20, initial_loss=initial,
        mean_seconds_per_update=statistics.mean(seconds), median_seconds_per_update=statistics.median(seconds),
        seconds_per_update_min=min(seconds), seconds_per_update_max=max(seconds),
        estimated_12000_training_hours=statistics.mean(seconds) * 12000 / 3600,
        checkpoint_seconds=checkpoint_seconds,
        peak_allocated_gib=max(row['train/peak_allocated_gib'] for row in rows),
        peak_reserved_gib=max(row['train/peak_reserved_gib'] for row in rows),
        peak_scope='maximum across all eight ranks, training before final checkpoint',
        runtime_summary=json.loads((args.training_output / 'runtime-summary.json').read_text()),
        checkpoint=str(checkpoint), native_reload_generate=True, smoke_generation_tokens=tokens.numel(),
        smoke_generation=reply, generation_is_smoke_not_benchmark=True,
        formal_initialization='fresh seed42 and base weights; never resume these smoke weights',
        formal_global_sequences_per_update=8 * 1 * 4)
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
