"""Evaluate pinned local math data through the original scripts.eval graders.

Run on compute after asset verification. Backend hf supports all registered
retrofits; backend minisgl uses the separate official minisgl environment.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import torch
import yaml

from scripts.eval import Servers, run
from scripts.serve import recurrent_serving_dtype

BENCHMARK_FILES = dict(math500='MATH-500.jsonl', olympiadbench='OlympiadBench.jsonl',
                       amc23='AMC23.jsonl', aime25='AIME25.jsonl', aime26='AIME26.jsonl')
CODE_BENCHMARKS = ('humaneval_plus', 'mbpp_plus')


def guard_generation_budget(client, max_new_tokens, context_capacity=None):
    """Reject an insufficient context before any request can lose output tokens."""
    original = client.generate
    observed = dict(max_prompt_tokens=0, max_new_tokens=max_new_tokens,
                    context_capacity=context_capacity)
    lock = threading.Lock()

    def generate(prompts):
        longest = max((len(prompt) for prompt in prompts), default=0)
        if context_capacity is not None and longest + max_new_tokens > context_capacity:
            raise ValueError('Prompt plus full output budget exceeds serving context capacity')
        with lock:
            observed['max_prompt_tokens'] = max(observed['max_prompt_tokens'], longest)
        return original(prompts)

    client.generate = generate
    return observed


def prepare_tasks(source, data_root, benchmarks, tasks):
    shutil.copytree(source, tasks)
    data_hashes = {}
    for benchmark in benchmarks:
        data = (data_root / BENCHMARK_FILES[benchmark]).resolve()
        assert data.is_file()
        # Retain the full original template/judge, changing only the data source.
        task = tasks / (benchmark + '.yaml')
        original = task.read_text()
        if 'dataset_kwargs:' in original:
            original = original.split('dataset_kwargs:')[0]
        original = '\n'.join(line for line in original.splitlines() if not line.startswith('dataset_path:')) + '\n'
        original += 'dataset_path: json\ndataset_kwargs:\n  data_files:\n    test: ' + json.dumps(str(data)) + '\n'
        if benchmark == 'amc23':
            original += 'doc_to_text: "{{question | trim}}\\n\\nPlease reason step by step, and put your final answer within \\\\boxed{}."\n'
        task.write_text(original)
        with data.open('rb') as handle:
            data_hashes[benchmark] = dict(path=str(data), sha256=hashlib.file_digest(handle, 'sha256').hexdigest(),
                                          rows=sum(1 for _ in data.open()))
    for name in ('utils.py', '_math_template_yaml'):
        assert (source / name).read_bytes() == (tasks / name).read_bytes()
    return data_hashes



def server_command(checkpoint, backend, python, port, evaluation, evaluation_config,
                   batch_size=4, status=None, context_capacity=None, server_dtype=None):
    """Build the serving command shared by full evaluation and transport checks."""
    if backend not in ('hf', 'minisgl'):
        raise ValueError('Unknown inference backend')
    if backend == 'minisgl':
        server_dtype = recurrent_serving_dtype(Path(checkpoint), server_dtype)
    if server_dtype is not None and (backend != 'minisgl' or server_dtype not in ('float16', 'bfloat16')):
        raise ValueError('An explicit server dtype requires MiniSGL float16/bfloat16')
    command = [str(python), '-m', 'scripts.serve_hf' if backend == 'hf' else 'minisgl',
               '--checkpoint' if backend == 'hf' else '--model-path', str(checkpoint), '--port', str(port)]
    if backend == 'hf':
        command += ['--evaluation-config', str(evaluation_config), '--batch-size', str(batch_size),
                    '--status', str(status)]
    else:
        if context_capacity is None:
            context_capacity = 2 * evaluation['max_new_tokens']
        command += ['--sampling', json.dumps(evaluation['sampling'] | dict(max_tokens=evaluation['max_new_tokens'])),
                    '--max-seq-len-override', str(context_capacity)]
        if server_dtype is not None:
            command += ['--dtype', server_dtype]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('hf', 'minisgl'), required=True)
    parser.add_argument('--server-python', default=sys.executable)
    parser.add_argument('--server-dtype', choices=('float16', 'bfloat16'), help='Explicit MiniSGL inference precision')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--port', type=int, default=30080)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--benchmarks', nargs='+', choices=[*BENCHMARK_FILES, *CODE_BENCHMARKS], default=['math500'])
    parser.add_argument('--apptainer', type=Path, help='Explicit non-setuid Apptainer binary for optional code benchmarks')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--evaluation-config', type=Path, default=Path('configs/eval.yaml'))
    args = parser.parse_args()
    if args.backend == 'hf' and args.server_dtype is not None:
        parser.error('--server-dtype is specific to minisgl')
    if args.backend == 'minisgl':
        args.server_dtype = recurrent_serving_dtype(args.checkpoint, args.server_dtype)
    if not 1 <= args.gpus <= torch.cuda.device_count():
        parser.error('Requested GPUs are not visible')
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent / 'tasks'
    tasks = args.output / 'tasks'
    data_hashes = prepare_tasks(source, args.data, [name for name in args.benchmarks if name in BENCHMARK_FILES], tasks)
    evaluation = yaml.safe_load(args.evaluation_config.read_text())
    assert evaluation['sampling'] == dict(temperature=.6, top_p=.95, top_k=20)
    assert evaluation['max_new_tokens'] == 32768
    # Context includes the prompt. Preserve the full configured output budget.
    context_capacity = 2 * evaluation['max_new_tokens'] if args.backend == 'minisgl' else None
    if any(name in CODE_BENCHMARKS for name in args.benchmarks):
        if args.apptainer:
            assert args.apptainer.is_file() and os.access(args.apptainer, os.X_OK)
            os.environ['PATH'] = str(args.apptainer.resolve().parent) + os.pathsep + os.environ['PATH']
        assert shutil.which('apptainer'), 'Code evaluation requires a validated Apptainer installation'
        for name in args.benchmarks:
            if name in CODE_BENCHMARKS:
                entry = evaluation['benchmarks'][name]
                problems = (args.data / Path(entry['problems']).name).resolve()
                image = (args.data / Path(entry['image']).name).resolve()
                assert problems.is_file() and image.is_dir()
                entry['problems'], entry['image'] = str(problems), str(image)
                with problems.open('rb') as handle:
                    checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
                data_hashes[name] = dict(path=str(problems), sha256=checksum,
                    rows=sum(1 for _ in problems.open()), sandbox=str(image))
    environment = os.environ.copy()
    environment.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       NO_PROXY='127.0.0.1,localhost,::1', no_proxy='127.0.0.1,localhost,::1')
    os.environ.update(NO_PROXY=environment['NO_PROXY'], no_proxy=environment['no_proxy'],
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    visible = environment.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else [str(index) for index in range(torch.cuda.device_count())]
    processes, handles, urls = [], [], []
    started = time.perf_counter()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        for index in range(args.gpus):
            port = args.port + index * 2
            command = server_command(args.checkpoint.resolve(), args.backend, args.server_python, port,
                evaluation, args.evaluation_config.resolve(), batch_size=args.batch_size,
                status=args.output / f'server{index}-status.json', context_capacity=context_capacity,
                server_dtype=args.server_dtype)
            handle = (args.output / f'server{index}.log').open('x')
            handles.append(handle)
            processes.append(subprocess.Popen(command, env=environment | dict(CUDA_VISIBLE_DEVICES=devices[index]),
                             stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
            urls.append(f'http://127.0.0.1:{port}')
        deadline = time.monotonic() + 1200
        waiting = set(urls)
        while waiting:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('A server exited before readiness; inspect its immutable log')
            if time.monotonic() > deadline:
                raise TimeoutError('Server readiness exceeded twenty minutes; no automatic retry')
            for url in list(waiting):
                try:
                    with urllib.request.urlopen(url + '/v1/models', timeout=2) as response:
                        assert json.load(response)['data'][0]['root'] == str(args.checkpoint.resolve())
                    waiting.remove(url)
                except OSError:
                    pass
            if waiting:
                time.sleep(2)
        (args.output / 'protocol.json').write_text(json.dumps(dict(backend=args.backend,
            checkpoint=str(args.checkpoint.resolve()), evaluation=evaluation, seed=args.seed, data=data_hashes,
            tasks_path=str(tasks), grader='unchanged scripts.eval + scripts/tasks/utils.py',
            serving_context_capacity=context_capacity, server_dtype=args.server_dtype,
            judge_sha256=hashlib.sha256((tasks / 'utils.py').read_bytes()).hexdigest()), indent=2) + '\n')
        client = Servers.connect(urls, args.output / 'replies.jsonl', args.seed)
        input_budget = guard_generation_budget(client, evaluation['max_new_tokens'], context_capacity)
        try:
            scores = run(client, evaluation, args.benchmarks, args.output, args.seed, tasks_path=tasks)
        finally:
            client.pool.shutdown()
        if args.backend == 'minisgl':
            for index in range(args.gpus):
                assert 'Adjust max_tokens to' not in (args.output / f'server{index}.log').read_text(), 'Server shortened an output budget'
        (args.output / 'input-budget-verification.json').write_text(json.dumps(input_budget, indent=2) + '\n')
        expected = dict(math500=500, olympiadbench=675, amc23=40, aime25=30, aime26=30,
                        humaneval_plus=164, mbpp_plus=378)
        for benchmark in args.benchmarks:
            assert scores[benchmark]['documents'] == expected[benchmark], 'Partial benchmark is not complete'
        (args.output / 'evaluation-complete.json').write_text(json.dumps(dict(scores=scores,
            elapsed_seconds=time.perf_counter() - started, finished_at=datetime.now(timezone.utc).isoformat(),
            full_benchmarks=args.benchmarks), indent=2) + '\n')
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    main()
