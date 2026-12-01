"""Run source acquisition, installation and official tests inside a PT worker."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import sys
import time
import traceback
import xml.etree.ElementTree as ET


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)



def run_captured(argv, *, cwd=None, env=None, timeout=None):
    """Capture through files so long deadlines never enter poll(int milliseconds)."""
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8', errors='replace') as stdout, \
         tempfile.TemporaryFile(mode='w+', encoding='utf-8', errors='replace') as stderr:
        with subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr) as process:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                stdout.seek(0); stderr.seek(0)
                raise subprocess.TimeoutExpired(argv, timeout, output=stdout.read(), stderr=stderr.read()) from None
            stdout.seek(0); stderr.seek(0)
            return subprocess.CompletedProcess(argv, process.returncode, stdout.read(), stderr.read())


def main():
    attempt = Path(sys.argv[1]).resolve()
    inputs, outputs = attempt / 'inputs', attempt / 'outputs'
    config = json.loads((inputs / 'config.json').read_text())
    workspace = Path(config['workspace'])
    assert str(attempt) == config['attempt_root']
    assert os.environ.get('LOOPRES_JOB_NAME') == config['job_name']
    assert not (outputs / 'worker-start.json').exists()
    __import__('resource').setrlimit(__import__('resource').RLIMIT_CORE, (0, 0))
    started = time.perf_counter()
    write_json(outputs / 'worker-start.json', dict(time=stamp(), pid=os.getpid(), uid=os.getuid(),
               hostname=__import__('socket').gethostname()))
    secrets = []

    def redact(text):
        for value in sorted(secrets, key=len, reverse=True):
            if value:
                text = text.replace(value, '[REDACTED]')
        text = re.sub(r'(?i)(https?://)[^\s/@]+:[^\s/@]+@', r'\1[REDACTED]@', text)
        text = re.sub(r'\bhf_[A-Za-z0-9]+\b', '[REDACTED_HF_TOKEN]', text)
        return text

    keep = {'PATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES',
            'NVIDIA_DRIVER_CAPABILITIES', 'CUDA_HOME', 'CUDA_PATH'}
    environment = {key: value for key, value in os.environ.items() if key in keep}
    runtime = outputs / 'runtime'
    for name in ('home', 'config', 'cache', 'data', 'tmp', 'torch'):
        (runtime / name).mkdir(parents=True)
    local_tmp = Path('/tmp') / config['job_name']
    local_tmp.mkdir(parents=True, exist_ok=False)
    environment.update(HOME=str(runtime / 'home'), XDG_CONFIG_HOME=str(runtime / 'config'),
        XDG_CACHE_HOME=str(runtime / 'cache'), XDG_DATA_HOME=str(runtime / 'data'),
        TMPDIR=str(local_tmp), TORCH_HOME=str(runtime / 'torch'),
        HF_HOME=str(runtime / 'cache/huggingface'), PIP_CACHE_DIR=str(runtime / 'cache/pip'),
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
        NO_PROXY='127.0.0.1,localhost,::1', no_proxy='127.0.0.1,localhost,::1', WANDB_MODE='offline', WANDB_DIR=str(runtime / 'wandb'), OMP_NUM_THREADS='4',
        MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', GIT_TERMINAL_PROMPT='0')
    environment['TRITON_CACHE_DIR'] = str(local_tmp / 'triton')
    environment['TORCHINDUCTOR_CACHE_DIR'] = str(local_tmp / 'inductor')
    os.environ.clear(); os.environ.update(environment)
    commands = []

    def run(argv, phase, timeout=1800, cwd=None, check=True):
        write_json(outputs / 'progress.json', dict(phase=phase, updated_at=stamp()))
        commands.append(dict(phase=phase, argv=argv, cwd=str(cwd or workspace), started_at=stamp()))
        write_json(outputs / 'commands.json', commands)
        try:
            done = run_captured(argv, cwd=cwd or workspace, env=environment, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            text = (error.stdout or b'')
            if isinstance(text, bytes):
                text = text.decode(errors='replace')
            (outputs / (phase + '.log')).write_text(redact(text) + '\nTIMEOUT\n')
            raise RuntimeError(f'{phase} timed out') from None
        log = redact(done.stdout + '\n' + done.stderr)
        (outputs / (phase + '.log')).write_text(log)
        commands[-1].update(returncode=done.returncode, finished_at=stamp())
        write_json(outputs / 'commands.json', commands)
        if check and done.returncode:
            raise RuntimeError(f'{phase} failed with code {done.returncode}; see redacted log')
        return done

    try:
        for relative, expected in json.loads((inputs / 'manifest.json').read_text()).items():
            path = inputs / relative
            assert path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            with path.open('rb') as handle:
                assert hashlib.file_digest(handle, 'sha256').hexdigest() == expected, relative
        environment.update(PYTHONPATH=str(inputs / 'project'), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        revision = run(['git', 'rev-parse', 'HEAD'], 'upstream-revision', 30).stdout.strip()
        assert revision == config['upstream_commit']
        venv = workspace / '.venv-loopres'
        python = str(venv / 'bin/python')
        assert (venv / 'bin/python').exists()
        write_json(outputs / 'temp-location.json', dict(tmpdir=str(local_tmp), triton_cache=environment['TRITON_CACHE_DIR'], reason='Compute-local temporary build and mmap cleanup; original failed attempt is unchanged'))
        run([python, str(inputs / 'runtime_probe.py')], 'image-runtime-probe', 120)
        probe = json.loads((outputs / 'image-runtime-probe.log').read_text().splitlines()[0])
        assert probe['cuda_available'] and probe['device_count'] == config['resources']['gpus_per_node']
        candidates = [Path('/usr/local/cuda/include'), Path('/usr/local/cuda/targets/x86_64-linux/include')]
        for base in (Path('/usr/local/lib/python3.12/dist-packages'), workspace / '.venv-loopres/lib/python3.12/site-packages'):
            candidates += [base / 'nvidia/cuda_runtime/include', base / 'nvidia/cuda_nvcc/include', base / 'nvidia/cu13/include']
        headers = [str(path) for path in candidates if (path / 'cuda.h').is_file()]
        write_json(outputs / 'cuda-headers.json', dict(cuda_h_directories=headers))
        assert headers, 'No CUDA driver headers found in the pinned image'
        environment['CPATH'] = os.pathsep.join(headers)
        assembler = Path('/usr/local/cuda/bin/ptxas')
        assert assembler.is_file() and os.access(assembler, os.X_OK), 'Image CUDA ptxas is missing'
        environment['TRITON_PTXAS_PATH'] = str(assembler)
        write_json(outputs / 'cuda-toolchain.json', dict(CPATH=environment['CPATH'], TRITON_PTXAS_PATH=str(assembler)))
        run([str(assembler), '--version'], 'ptxas-version', 30)
        diagnostics = '''import json,sysconfig,pathlib,torch
from triton.runtime import driver
p=pathlib.Path(sysconfig.get_path('include'))/'Python.h'
print(json.dumps(dict(python_header_exists=p.is_file(),include_path=str(p.parent))),flush=True)
print('triton_device',driver.active.get_current_device(),flush=True)
'''
        run([python, '-c', diagnostics], 'triton-driver-preflight', 180)
        run([python, '-m', 'pip', 'freeze', '--all'], 'installed-package-versions', 120)
        run([python, str(inputs / 'runtime_probe.py')], 'venv-runtime-probe', 120)
        resolved = json.loads((outputs / 'venv-runtime-probe.log').read_text().splitlines()[0])
        assert resolved['transformers'] == '4.52.4'
        assert resolved['qwen3_update_causal_mask_present']
        write_json(outputs / 'venv-runtime.json', resolved)
        run([python, '-m', 'pytest', 'tests/test_eval_worker_process.py', '-q', '-o',
             'cache_dir=' + str(local_tmp / 'pytest-cache'), '--junitxml', str(outputs / 'timeout-regression.xml')],
            'long-timeout-regression', 180, cwd=inputs / 'project')
        run([python, str(inputs / 'evaluate.py'), str(attempt)],
            'full-minisgl-checkpoint-benchmarks', 45 * 24 * 3600, cwd=inputs / 'project')
        summary = json.loads((outputs / 'checkpoint-benchmarks-complete.json').read_text())
        assert config['checkpoint_step'] == 12000
        expected = 4187
        assert summary['passed'] and summary['requested_sample_slots'] == expected
        assert 0 < summary['generations'] <= expected
        assert summary['checkpoint_step'] == config['checkpoint_step'] and summary['baseline'] == config['baseline']
        assert summary['backend'] == 'minisgl' and summary['scores']['math500']['documents'] == 500
        assert not summary['full_reproduction_complete']
        write_json(outputs / 'progress.json', dict(phase='complete', updated_at=stamp()))
        artifacts = {}
        for path in outputs.iterdir():
            if path.is_file():
                artifacts[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write_json(outputs / 'artifacts-complete.json', dict(files=artifacts, completed_at=stamp()))
        for path in outputs.rglob('*'):
            if path.is_symlink():
                continue  # Runtime package caches may contain links; never follow them.
            os.chmod(path, 0o755 if path.is_dir() else 0o644)
            if path.stat().st_uid != config['owner_uid']:
                os.chown(path, config['owner_uid'], config['owner_gid'])
        write_json(outputs / 'exit.json', dict(exit_code=0, finished_at=stamp(), wall_seconds=time.perf_counter() - started))
        (outputs / 'SUCCESS').write_text('This baseline checkpoint completed all five full mathematical benchmarks and, for the final checkpoint, both full code benchmarks via validated MiniSGL continuous batching with original sampling and grading. Full reproduction still requires the other runs/results and final report.\n')
    except BaseException as error:
        write_json(outputs / 'exit.json', dict(exit_code=1, finished_at=stamp(),
                   error=type(error).__name__, detail=redact(str(error)), wall_seconds=time.perf_counter() - started))
        (outputs / 'worker-error.log').write_text(redact(traceback.format_exc()))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
