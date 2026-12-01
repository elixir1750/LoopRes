"""One fresh full-schedule baseline run, gated on both real training smokes."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import torch
from transformers import AutoModelForCausalLM
import yaml
from loopres.data import Dataset, pack, chat_prompt, load_tokenizer


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    attempt = Path(sys.argv[1]).resolve()
    config = json.loads((attempt / 'inputs/config.json').read_text())
    workspace, output, project = Path(config['workspace']), attempt / 'outputs', attempt / 'inputs/project'
    kind = config['baseline']
    __import__('resource').setrlimit(__import__('resource').RLIMIT_CORE, (0, 0))
    assert kind in ('huginn', 'ouro')
    assert config['resources']['gpus_per_node'] == torch.cuda.device_count() == 8
    assets, smoke = Path(config['asset_attempt']), Path(config['smoke_attempt'])
    for prerequisite in (assets, smoke):
        assert (prerequisite / 'outputs/SUCCESS').is_file()
        assert json.loads((prerequisite / 'outputs/exit.json').read_text())['exit_code'] == 0
    smokes = json.loads((smoke / 'outputs/both-smokes-complete.json').read_text())
    assert {row['baseline'] for row in smokes} == {'huginn', 'ouro'}
    for row in smokes:
        assert row['passed'] and row['updates'] == 20 and row['native_reload_generate']
        assert row['initial_loss']['passed'] and row['initial_loss']['world_size'] == 8
        assert row['runtime_summary']['world_size'] == 8
        assert row['formal_global_sequences_per_update'] == 32
    stats = json.loads((assets / 'outputs/data-statistics.json').read_text())['Qwen3-8B']
    dataset = Dataset(workspace / 'data/Qwen3-8B-16k/train')
    packed = pack(dataset.lengths, 16384, 42)
    assert len(packed) == stats['packed_samples_seed42'] == 241914
    available = (len(packed) // 8) // 2
    total = min(available, 12000)
    assert available == 15119 and total == 12000
    assert math.ceil(.03 * total) == 360
    storage = Path(config['storage_attempt'])
    assert (storage / 'outputs/SUCCESS').is_file()
    storage_ready = json.loads((storage / 'outputs/storage-ready.json').read_text())
    assert storage_ready['passed'] and storage_ready['core_dumps_disabled_for_future_jobs']
    assert storage_ready.get('checkpoint_policy') == dict(save_steps=1000, save_total_limit=1,
        publish_before_delete=True), 'Fresh storage proof required for checkpoint rotation'
    assert storage_ready.get('runtime_logging_capacity_verified') and storage_ready.get('all_worker_outputs_on_dhw'), 'DHW log/checkpoint storage was not verified'
    own_storage = json.loads((output / 'dhw-storage-preflight.json').read_text())
    assert own_storage['passed'] and own_storage['all_worker_outputs_on_dhw']
    assert Path(config['output_root']).is_relative_to(Path('/plm-dhw/zhangleheng/LoopRes'))
    validation = Path(config['validation_attempt'])
    assert (validation / 'outputs/SUCCESS').is_file()
    assert json.loads((validation / 'outputs/exit.json').read_text())['exit_code'] == 0
    regression = json.loads((validation / 'outputs/checkpoint-rotation-validation.json').read_text())
    assert regression['passed'] and regression['save_reload_resume_both_baselines']
    for relative in ('scripts/train.py', 'scripts/checkpointing.py'):
        assert digest(project / relative) == digest(validation / 'inputs/project' / relative)
    write(output / 'paper-schedule-preflight.json', dict(teacher='Qwen3-8B', packed_samples=len(packed),
        available_steps=available, actual_schedule_steps=total, global_batch=16, warmup_steps=360,
        dataset=str(workspace / 'data/Qwen3-8B-16k/train'), storage_attempt=str(storage),
        previous_smoke_global_batch=32, prior_smokes_are_source_and_runtime_evidence=True))
    # Bind training semantics to the source that actually passed the eight-GPU smokes.
    source_files = sorted(path.relative_to(project) for path in (project / 'loopres').rglob('*.py'))
    source_checks = {}
    for relative in source_files:
        expected = digest(smoke / 'inputs/project' / relative)
        assert digest(project / relative) == expected, str(relative)
        source_checks[str(relative)] = expected
    assert (output / 'installed-package-versions.log').read_bytes() == (smoke / 'outputs/installed-package-versions.log').read_bytes(), 'Training dependency drift'
    manifest = json.loads((assets / 'outputs/asset-manifest.json').read_text())['files']
    checked = {}
    for relative, entry in manifest.items():
        if not relative.startswith(('checkpoints/Qwen3-1.7B-Base/', 'data/Qwen3-8B-16k/')):
            continue
        path = workspace / relative
        assert path.is_file() and not path.is_symlink() and path.stat().st_size == entry['bytes']
        assert digest(path) == entry['sha256'], relative
        checked[relative] = entry
    assert any(name.endswith('tokens.npy') for name in checked)
    assert any(name.endswith('model.safetensors') for name in checked)
    write(output / 'training-input-verification.json', checked)
    settings = yaml.safe_load((project / f'configs/{kind}_2x.yaml').read_text())
    settings['model']['name'] = str(workspace / 'checkpoints/Qwen3-1.7B-Base')
    settings['data']['train'] = str(workspace / 'data/Qwen3-8B-16k/train')
    training = settings['training']
    assert settings['model']['baseline'] == kind
    assert settings['model']['attn_implementation'] == 'flash_attention_2'
    assert settings['data']['sample_length'] == 16384
    required = dict(seed=42, epochs=1, max_steps=12000, save_steps=1000, save_total_limit=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        learning_rate=3e-5, adam_beta1=.9, adam_beta2=.95, weight_decay=.01,
        max_grad_norm=1., warmup_ratio=.03, lr_scheduler_type='cosine_with_min_lr', gradient_checkpointing=True)
    assert all(training[key] == value for key, value in required.items())
    assert training['lr_scheduler_kwargs'] == dict(min_lr_rate=.1)
    training['output_dir'] = str(Path(config['output_root']) / 'train')
    training['run_name'] = config['job_name']
    rendered = output / 'formal-config.yaml'
    rendered.write_text(yaml.safe_dump(settings, sort_keys=False))
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8',
               '-m', 'scripts.train', '--config', str(rendered)]
    write(output / 'formal-protocol.json', dict(baseline=kind, exact_training_argv=command,
        model_files_matching_passed_smokes=source_checks, checkpoint_validation_attempt=str(validation), both_real_smokes=smokes, prior_smokes_global_batch=32, new_schedule_preflight='paper-schedule-preflight.json',
        requested_max_steps=12000, epochs=1, actual_schedule_steps=total,
        horizon='Paper 12000 actual updates; 8B teacher, 15119 available updates at global batch 16', teacher='Qwen3-8B', warmup_steps=360,
        fresh_base_seed42=True, resume_smoke_checkpoint=False, global_sequences_per_update=16,
        loss_definition='Uniform mean of two per-loop token CEs' if kind == 'ouro' else 'Final-loop token CE',
        save_steps=1000, save_total_limit=1, checkpoint_steps=list(range(1000, total+1, 1000)),
        retained_checkpoints_at_completion=[total], intermediate_benchmark_evaluation=False,
        estimates=dict(prior_global32_seconds_per_update=next(row for row in smokes if row['baseline'] == kind)['mean_seconds_per_update'],
                       projected_global16_hours=next(row for row in smokes if row['baseline'] == kind)['mean_seconds_per_update'] * .5 * total / 3600,
                       projection_assumes_half_microbatch_work=True, new_protocol_measurement_required=True),
        full_benchmark_evaluation_still_required=True, full_reproduction_complete=False))
    write(output / 'formal-progress.json', dict(phase='training', baseline=kind, schedule_steps=total,
        updated_at=datetime.now(timezone.utc).isoformat()))
    with (output / 'full-training.log').open('x') as log:
        subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=14 * 24 * 3600)
    train = output / 'train'
    metrics = [json.loads(line) for line in (train / 'train-metrics.jsonl').open()]
    assert [row['step'] for row in metrics] == list(range(1, total + 1))
    assert all(all(math.isfinite(value) for value in row.values()) for row in metrics)
    assert math.isclose(metrics[359]['train/lr'], 3e-5, rel_tol=1e-12)
    assert math.isclose(metrics[-1]['train/lr'], 3e-6, rel_tol=1e-12)
    runtime = json.loads((train / 'runtime-summary.json').read_text())
    assert runtime['completed_steps'] == runtime['updates_this_process'] == runtime['schedule_steps'] == total
    assert runtime['requested_max_steps'] == 12000 and runtime['world_size'] == 8
    checkpoint_files = {}
    assert sorted(p.name for p in train.glob("checkpoint-*") if p.is_dir()) == [f"checkpoint-{total}"]
    for step in (total,):
        checkpoint = train / f'checkpoint-{step}'
        trainer = json.loads((checkpoint / 'trainer.json').read_text())
        alignment = trainer['alignment']
        assert trainer['step'] == step and alignment['world'] == 8
        assert alignment['seed'] == 42 and alignment['epochs'] == 1 and alignment['max_steps'] == 12000
        assert alignment['sample_length'] == 16384 and alignment['per_device_train_batch_size'] == 1
        assert alignment['gradient_accumulation_steps'] == 2
        assert alignment['train'] == settings['data']['train']
        assert (checkpoint / 'state/.metadata').is_file()
        assert all((checkpoint / f'state/rng-{rank}.pt').is_file() for rank in range(8))
        for path in sorted(checkpoint.rglob('*')):
            if path.is_file():
                assert not path.is_symlink()
                checkpoint_files[str(path.relative_to(output))] = dict(bytes=path.stat().st_size, sha256=digest(path))
    write(output / 'checkpoint-manifest.json', dict(files=checkpoint_files))
    checkpoint = train / f'checkpoint-{total}'
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2').cuda().eval()
    assert model.config.baseline == kind and model.config.effective_layers == 56
    tokenizer = load_tokenizer(str(checkpoint))
    prompt = chat_prompt(tokenizer, [{'role': 'user', 'content': 'What is 2 + 3? Give the answer in a box.'}])
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to('cuda')
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=128)[0, inputs.input_ids.shape[1]:]
    reply = tokenizer.decode(tokens, skip_special_tokens=True)
    assert tokens.numel() and reply.strip() and '\ufffd' not in reply
    seconds = [row['train/step_seconds'] for row in metrics[2:]]
    write(output / 'formal-training-complete.json', dict(training_passed=True, baseline=kind, teacher='Qwen3-8B', global_sequences_per_update=16,
        actual_updates=total, epochs=1, requested_max_steps=12000, fresh_seed42_initialization=True,
        all_loss_and_gradients_finite=True, runtime=runtime,
        mean_seconds_per_update=statistics.mean(seconds), median_seconds_per_update=statistics.median(seconds),
        peak_allocated_gib=max(row['train/peak_allocated_gib'] for row in metrics),
        peak_reserved_gib=max(row['train/peak_reserved_gib'] for row in metrics),
        checkpoint_seconds=sum(row.get('train/checkpoint_seconds', 0.) for row in metrics),
        checkpoints_verified=[total], save_steps=1000, save_total_limit=1, final_checkpoint_native_reload_generate=True,
        generation_tokens=tokens.numel(), generation=reply, generation_is_not_benchmark=True,
        benchmark_scores=False, full_reproduction_complete=False,
        finished_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
