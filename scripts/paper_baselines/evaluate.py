"""Full MiniSGL checkpoint benchmarks with original sampling and judges."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import sys


MATH = dict(math500=('MATH-500.jsonl', 500, 1), amc23=('AMC23.jsonl', 40, 16),
            aime25=('AIME25.jsonl', 30, 16), aime26=('AIME26.jsonl', 30, 16),
            olympiadbench=('OlympiadBench.jsonl', 675, 1))
CODE = dict(humaneval_plus=('HumanEvalPlus-v0.1.10.jsonl', 164, 4),
            mbpp_plus=('MbppPlus-v0.2.0.jsonl', 378, 2))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    attempt = Path(sys.argv[1]).resolve()
    config = json.loads((attempt / 'inputs/config.json').read_text())
    output, project, workspace = attempt / 'outputs', attempt / 'inputs/project', Path(config['workspace'])
    parent, kind, step = Path(config['training_attempt']), config['baseline'], config['checkpoint_step']
    assert kind in ('huginn', 'ouro') and step == 12000
    assert config['resources']['gpus_per_node'] == 4
    validation = Path(config['validation_attempt'])
    verified = validation / 'outputs'
    assert (verified / 'SUCCESS').is_file() and json.loads((verified / 'exit.json').read_text())['exit_code'] == 0
    assert json.loads((validation / 'evidence/result-verification.json').read_text())['passed']
    numeric = json.loads((verified / 'minisgl-recurrent-validation-complete.json').read_text())
    assert numeric['passed'] and numeric['fp32_semantics_passed'] and numeric['bf16_native_variability_calibration_passed']
    assert numeric['serving_dtype'] == 'float16'
    performance = Path(config['performance_attempt'])
    assert (performance / 'outputs/SUCCESS').is_file()
    assert json.loads((performance / 'outputs/exit.json').read_text())['exit_code'] == 0
    assert json.loads((performance / 'evidence/result-verification.json').read_text())['passed']
    performance_result = json.loads((performance / 'outputs/minisgl-recurrent-throughput-complete.json').read_text())
    assert performance_result['passed'] and performance_result['inference_dtype']['minisgl'] == 'float16'
    for relative in ('scripts/eval_pinned.py', 'scripts/serve.py'):
        assert digest(project / relative) == digest(performance / 'inputs/project' / relative), relative
    assert numeric['fused_operators'] and performance_result['fused_operators']
    minisgl_sources = {}
    for path in sorted((project / 'minisgl').rglob('*.py')):
        relative = path.relative_to(project)
        actual = digest(path)
        assert actual == digest(performance / 'inputs/project' / relative), str(relative)
        if str(relative) != 'minisgl/llm/llm.py':
            assert actual == digest(validation / 'inputs/project' / relative), str(relative)
        minisgl_sources[str(relative)] = actual
    proof_path = attempt / 'evidence/checkpoint-ready-proof.json'
    proof = json.loads(proof_path.read_text())
    parent_config = json.loads((parent / 'inputs/config.json').read_text())
    assert proof['training_attempt'] == str(parent) and proof['checkpoint_step'] == step
    assert proof['parent_job_id'] == parent_config['job_name'] and proof['parent_status'] in ('running', 'succeeded')
    assert proof['baseline'] == parent_config['baseline'] == kind
    protocol = json.loads((parent / 'outputs/formal-protocol.json').read_text())
    assert protocol['fresh_base_seed42'] and not protocol['resume_smoke_checkpoint']
    assert protocol['actual_schedule_steps'] == 12000 and protocol['epochs'] == 1
    assert protocol['teacher'] == 'Qwen3-8B'
    assert protocol['requested_max_steps'] == 12000 and protocol['global_sequences_per_update'] == 16
    for row in protocol['both_real_smokes']:
        assert row['passed'] and row['updates'] == 20 and row['native_reload_generate']
    source_files = sorted(path.relative_to(project) for path in (project / 'loopres').rglob('*.py'))
    source_files += [Path('scripts/serve_hf.py'), Path('scripts/eval.py'), Path('scripts/eval_pinned.py'),
                     Path('scripts/tasks/utils.py'), Path('configs/eval.yaml')]
    sources = {}
    for relative in source_files:
        value = digest(project / relative)
        source_parent = performance if str(relative) == 'scripts/eval_pinned.py' else parent
        assert value == digest(source_parent / 'inputs/project' / relative), str(relative)
        sources[str(relative)] = value
    assert sources['scripts/tasks/utils.py'] == '257c62127a5eff1aa1c8ee027a9b26a8679fa911cccdcc447497aae04a11ad98'
    assert (output / 'installed-package-versions.log').read_bytes() == (parent / 'outputs/installed-package-versions.log').read_bytes()
    checkpoint = parent / 'outputs/train' / f'checkpoint-{step}'
    assert checkpoint == Path(proof['checkpoint'])
    trainer_path = checkpoint / 'trainer.json'
    assert digest(trainer_path) == proof['trainer_sha256']
    trainer = json.loads(trainer_path.read_text())
    alignment = trainer['alignment']
    assert trainer['step'] == step and alignment['world'] == 8
    for key, value in dict(seed=42, epochs=1, max_steps=12000, sample_length=16384,
                           per_device_train_batch_size=1, gradient_accumulation_steps=2).items():
        assert alignment[key] == value
    assert (checkpoint / 'state/.metadata').is_file()
    assert all((checkpoint / f'state/rng-{rank}.pt').is_file() for rank in range(8))
    saved = json.loads((checkpoint / 'config.json').read_text())
    assert saved['baseline'] == kind and saved['architectures'] == ['RecurrentForCausalLM']
    assert saved['num_hidden_layers'] == 28
    assert saved['steps'] == (3 if kind == 'huginn' else 2)
    assert saved['loop_layers'] == ([7, 21] if kind == 'huginn' else [0, 28])
    weights = {path.name: dict(bytes=path.stat().st_size, sha256=digest(path))
               for path in sorted(checkpoint.iterdir()) if path.is_file() and not path.is_symlink()}
    assert 'model.safetensors' in weights and weights['model.safetensors']['bytes'] > 3_000_000_000
    rows = []
    with (parent / 'outputs/train/train-metrics.jsonl').open() as handle:
        for line in handle:
            if not line.endswith('\n'):
                break  # Only a concurrently appended final line may be incomplete.
            row = json.loads(line)
            if row['step'] > step:
                break
            rows.append(row)
    assert [row['step'] for row in rows] == list(range(1, step + 1))
    assert all(all(math.isfinite(value) for value in row.values()) for row in rows)
    save(output / 'training-metrics-at-checkpoint.json', dict(baseline=kind, checkpoint_step=step,
        loss_definition=protocol['loss_definition'], updates=rows,
        mean_seconds_per_update=statistics.mean(row['train/step_seconds'] for row in rows[2:]),
        peak_allocated_gib=max(row['train/peak_allocated_gib'] for row in rows),
        peak_reserved_gib=max(row['train/peak_reserved_gib'] for row in rows)))
    assets = Path(config['asset_attempt']) / 'outputs'
    assert (assets / 'SUCCESS').is_file() and json.loads((assets / 'exit.json').read_text())['exit_code'] == 0
    manifest = json.loads((assets / 'asset-manifest.json').read_text())['files']
    tasks = MATH | CODE
    data = output / 'benchmarks'
    data.mkdir(exist_ok=False)
    data_files = {}
    for name, (filename, count, samples) in tasks.items():
        source = workspace / 'data/benchmarks' / filename
        entry = manifest['data/benchmarks/' + filename]
        assert source.is_file() and not source.is_symlink() and source.stat().st_size == entry['bytes']
        assert digest(source) == entry['sha256'] and sum(1 for _ in source.open()) == count
        shutil.copyfile(source, data / filename)
        assert digest(data / filename) == entry['sha256']
        data_files[name] = dict(filename=filename, rows=count, samples=samples, sha256=entry['sha256'])
    runtime, apptainer, limitation = None, None, None
    if step == 12000:
        runtime = workspace / 'exp/tests/261128-105008_evalplus-verified-original-runtime-publication'
        ready = json.loads((runtime / 'outputs/evalplus-runtime-ready.json').read_text())
        assert (runtime / 'outputs/SUCCESS').is_file() and json.loads((runtime / 'outputs/exit.json').read_text())['exit_code'] == 0
        assert ready['original_exec_flags_verified'] and ready['original_grading_retained']
        image, apptainer = Path(ready['sandbox']), Path(ready['executable'])
        assert image == workspace / 'data/benchmarks/evalplus-v0.3.1'
        assert apptainer.is_file() and os.access(apptainer, os.X_OK)
        runtime_manifest = runtime / 'outputs/evalplus-sandbox-manifest.json'
        verified = json.loads((runtime / 'evidence/result-verification.json').read_text())
        assert digest(runtime_manifest) == verified['sandbox_manifest_sha256']
        entries = json.loads(runtime_manifest.read_text())
        assert len(entries) == verified['sandbox_manifest_entries'] == 31393
        for relative, entry in entries.items():
            path = image / relative
            assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
            if entry['type'] == 'symlink':
                assert path.is_symlink() and os.readlink(path) == entry['target'], relative
            else:
                assert entry['type'] == 'file' and path.is_file() and not path.is_symlink(), relative
                assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], relative
        (data / image.name).symlink_to(image, target_is_directory=True)
        assert (data / image.name).resolve() == image
        limitation = runtime / 'outputs' / ready['limitations_file']
        save(output / 'original-code-runtime-verification.json', dict(runtime_attempt=str(runtime),
            sandbox_manifest_sha256=digest(runtime_manifest), entries=len(entries), apptainer=str(apptainer),
            apptainer_sha256=digest(apptainer), original_grading=True, limitations=json.loads(limitation.read_text())))
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    assert hard == resource.RLIM_INFINITY or hard >= config['resources']['gpus_per_node'] * 256 + 128
    save(output / 'checkpoint-evaluation-input-verification.json', dict(training_attempt=str(parent),
        checkpoint=str(checkpoint), step=step, baseline=kind, checkpoint_files=weights,
        readiness_proof_sha256=digest(proof_path), data=data_files, sources=sources,
        backend='minisgl', sampler=dict(temperature=.6, top_p=.95, top_k=20, max_new_tokens=32768),
        validated_minisgl_recurrent_adapter=True, minisgl_sources=minisgl_sources, validation_attempt=str(validation), original_judge_retained=True, final_code_required=step == 12000))
    # Complete priority maths first, then the rest; every benchmark retains all
    # original documents/samples and its seed0 protocol. Final code is mandatory.
    stages = [('priority-math', ['math500', 'amc23', 'aime25']),
              ('remaining-math', ['aime26', 'olympiadbench'])]
    if step == 12000:
        stages.append(('code', list(CODE)))
    scores, completed, generation_count, requested_slots, cap_count, maximum_length = {}, [], 0, 0, 0, 0
    for stage, names in stages:
        destination = output / stage
        save(output / 'checkpoint-evaluation-progress.json', dict(stage=stage, baseline=kind,
            checkpoint_step=step, completed_stages=completed, expected_benchmarks=names,
            updated_at=datetime.now(timezone.utc).isoformat()))
        arguments = [sys.executable, '-m', 'scripts.eval_pinned', '--checkpoint', str(checkpoint),
            '--data', str(data), '--output', str(destination), '--backend', 'minisgl', '--gpus', '4',
            '--server-python', str(workspace / '.venv-minisgl/bin/python'), '--server-dtype', 'float16',
            '--batch-size', '4', '--benchmarks', *names, '--seed', '0',
            '--evaluation-config', str(project / 'configs/eval.yaml')]
        if stage == 'code':
            arguments += ['--apptainer', str(apptainer)]
        with (output / (stage + '.log')).open('x') as log:
            result = subprocess.run(arguments, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=14 * 24 * 3600)
        assert result.returncode == 0, stage + ' failed; preserve partial outputs, no automatic retry'
        result = json.loads((destination / 'evaluation-complete.json').read_text())
        protocol = json.loads((destination / 'protocol.json').read_text())
        assert set(result['full_benchmarks']) == set(names)
        assert protocol['server_dtype'] == 'float16'
        assert protocol['backend'] == 'minisgl' and protocol['seed'] == 0 and protocol['checkpoint'] == str(checkpoint)
        assert protocol['evaluation']['sampling'] == dict(temperature=.6, top_p=.95, top_k=20)
        assert protocol['evaluation']['max_new_tokens'] == 32768
        assert protocol['judge_sha256'] == sources['scripts/tasks/utils.py']
        for name in names:
            filename, count, samples = tasks[name]
            assert protocol['evaluation']['benchmarks'][name]['samples'] == samples
            assert 'limit' not in protocol['evaluation']['benchmarks'][name]
            assert protocol['data'][name]['sha256'] == data_files[name]['sha256']
            assert protocol['data'][name]['rows'] == count and result['scores'][name]['documents'] == count
            assert all(math.isfinite(value) for value in result['scores'][name].values())
            if name in CODE:
                raw = json.loads((destination / name / 'samples_eval_results.json').read_text())['eval']
                problems = [json.loads(line) for line in (data / filename).open()]
                assert set(raw) == {problem['task_id'] for problem in problems}
                assert all(len(entries) == samples for entries in raw.values())
                for mode in ('base', 'plus'):
                    independent = sum(sum(row[mode + '_status'] == 'pass' for row in entries) / samples
                                      for entries in raw.values()) / count
                    assert math.isclose(independent, result['scores'][name]['pass_at_1,' + mode], rel_tol=0, abs_tol=1e-12)
        replies = [json.loads(line) for line in (destination / 'replies.jsonl').open()]
        expected = sum(tasks[name][1] * tasks[name][2] for name in names)
        assert len(replies) == len({(row['prompt'], row['seed']) for row in replies})
        assert 0 < len(replies) <= expected  # Original client may reuse an identical prompt/sample key.
        lengths = [len(row['tokens']) for row in replies]
        assert 0 <= min(lengths) <= max(lengths) <= 32768
        budget = json.loads((destination / 'input-budget-verification.json').read_text())
        assert budget['max_new_tokens'] == 32768 and budget['max_prompt_tokens'] > 0
        assert budget['context_capacity'] == 65536
        assert protocol['serving_context_capacity'] == 65536
        generation_count += len(replies)
        requested_slots += expected
        cap_count += sum(length == 32768 for length in lengths)
        maximum_length = max(maximum_length, max(lengths))
        scores.update(result['scores'])
        completed.append(stage)
        save(output / 'completed-benchmark-stages.json', dict(baseline=kind, checkpoint_step=step,
            completed_stages=completed, scores=scores, generations=generation_count,
            requested_sample_slots=requested_slots, all_requested_benchmarks_complete=False))
    expected = 4187
    assert requested_slots == expected and 0 < generation_count <= expected and set(scores) == set(tasks)
    files = {}
    for stage, _ in stages:
        for path in sorted((output / stage).rglob('*')):
            if path.is_file() and not path.is_symlink():
                files[str(path.relative_to(output))] = dict(bytes=path.stat().st_size, sha256=digest(path))
    save(output / 'benchmark-output-manifest.json', files)
    save(output / 'checkpoint-benchmarks-complete.json', dict(passed=True, baseline=kind,
        checkpoint_step=step, checkpoint=str(checkpoint), training_attempt=str(parent),
        backend='minisgl', serving_dtype='float16', validation_attempt=str(validation), performance_attempt=str(performance), minisgl_sources=minisgl_sources, teacher='Qwen3-8B', training_seed=42, evaluation_seed=0,
        benchmarks=list(tasks), scores=scores, generations=generation_count,
        requested_sample_slots=requested_slots, original_client_reused_slots=requested_slots-generation_count,
        samples={name: row[2] for name, row in tasks.items()},
        maximum_saved_output_tokens=maximum_length, generations_at_output_cap=cap_count,
        sampling=dict(temperature=.6, top_p=.95, top_k=20, max_new_tokens=32768),
        original_grading_retained=True, code_grading_limitations=str(limitation) if limitation else None,
        full_reproduction_complete=False, finished_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
