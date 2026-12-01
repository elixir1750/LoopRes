"""The required real 8xA100, 16k, GA4 twenty-update smoke for both baselines.

This helper runs only inside a frozen eight-GPU compute attempt after the
complete asset manifest exists. Synthetic integration tests never call it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.attempt / 'inputs/config.json').read_text())
    workspace, output = Path(config['workspace']), args.attempt / 'outputs'
    project = args.attempt / 'inputs/project'
    assert config['resources']['gpus_per_node'] == torch.cuda.device_count() == 8
    assert (args.assets / 'outputs/SUCCESS').is_file()
    assert json.loads((args.assets / 'outputs/exit.json').read_text())['exit_code'] == 0
    manifest = json.loads((args.assets / 'outputs/asset-manifest.json').read_text())
    # Re-read every training input and weight digest on compute, not login.
    checked = {}
    for relative, entry in manifest['files'].items():
        if relative.startswith(('checkpoints/Qwen3-1.7B-Base/', 'data/Qwen3-235B-A22B-16k/')):
            path = workspace / relative
            assert path.is_file() and not path.is_symlink() and path.stat().st_size == entry['bytes']
            with path.open('rb') as handle:
                assert hashlib.file_digest(handle, 'sha256').hexdigest() == entry['sha256'], relative
            checked[relative] = entry
    assert any(name.endswith('tokens.npy') for name in checked)
    assert any(name.endswith('.safetensors') for name in checked)
    (output / 'training-input-verification.json').write_text(json.dumps(checked, indent=2) + '\n')
    summaries = []
    for kind in ('huginn', 'ouro'):
        settings = yaml.safe_load((project / f'configs/{kind}_2x.yaml').read_text())
        settings['model']['name'] = str(workspace / 'checkpoints/Qwen3-1.7B-Base')
        settings['data']['train'] = str(workspace / 'data/Qwen3-235B-A22B-16k/train')
        training = settings['training']
        training['output_dir'] = str(output / kind / 'train')
        training['run_name'] = config['job_name'] + '-' + kind
        group = output / kind
        group.mkdir(parents=True, exist_ok=False)
        rendered = group / 'config.yaml'
        rendered.write_text(yaml.safe_dump(settings, sort_keys=False))
        initial = group / 'initial-loss.json'
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8']
        subprocess.run(command + ['-m', 'scripts.check_initial_loss', '--config', str(rendered),
                                 '--output', str(initial)], cwd=project, check=True)
        # Separate fresh process: smoke has the same seed and LR horizon as formal.
        subprocess.run(command + ['-m', 'scripts.train', '--config', str(rendered), '--stop-after', '20'],
                       cwd=project, check=True)
        summary = group / 'smoke-summary.json'
        subprocess.run([sys.executable, '-m', 'scripts.verify_training_smoke', '--training-output',
            training['output_dir'], '--initial-loss', str(initial), '--output', str(summary)],
            cwd=project, check=True)
        summaries.append(json.loads(summary.read_text()))
        (output / 'smoke-progress.json').write_text(json.dumps(dict(completed_baselines=[s['baseline'] for s in summaries]), indent=2))
    (output / 'both-smokes-complete.json').write_text(json.dumps(summaries, indent=2) + '\n')


if __name__ == '__main__':
    main()
