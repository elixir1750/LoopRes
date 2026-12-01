"""Publish complete checkpoints before rotating older recovery states."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

_NAME = re.compile(r"checkpoint-([0-9]+)")


def _file(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing, empty or linked checkpoint file: {path}")


def validate_checkpoint(directory: Path, step: int, world: int) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Invalid checkpoint directory: {directory}")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "trainer.json", "state/.metadata"):
        _file(directory / name)
    trainer = json.loads((directory / "trainer.json").read_text())
    if trainer["step"] != step or trainer["alignment"]["world"] != world:
        raise ValueError("Checkpoint step/world metadata mismatch")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        _file(index)
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise ValueError("Empty model shard index")
        for name in shards:
            if Path(name).name != name:
                raise ValueError("Unsafe model shard filename")
            _file(directory / name)
    else:
        _file(directory / "model.safetensors")
    shards = list((directory / "state").glob("*.distcp"))
    if not shards:
        raise ValueError("Missing distributed model/optimizer state")
    for shard in shards:
        _file(shard)
    for rank in range(world):
        _file(directory / "state" / f"rng-{rank}.pt")


def _remove(directory: Path, root: Path) -> None:
    if directory.parent != root or directory.is_symlink():
        raise ValueError("Refusing checkpoint deletion outside the run directory")
    shutil.rmtree(directory)


def prepare_checkpoint(output: Path, step: int, world: int) -> Path:
    """Discard a failed unpublished save only when a complete recovery state exists."""
    pending = output / f".checkpoint-{step}.pending"
    if (output / f"checkpoint-{step}").exists():
        raise FileExistsError(f"Checkpoint already published at step {step}")
    if pending.exists() or pending.is_symlink():
        recovery = []
        for path in output.iterdir():
            match = _NAME.fullmatch(path.name)
            if match and int(match[1]) < step and (path / "trainer.json").is_file():
                validate_checkpoint(path, int(match[1]), world)
                recovery.append(path)
        if not recovery:
            raise FileExistsError("Incomplete save exists without a validated recovery checkpoint")
        _remove(pending, output)
    pending.mkdir()
    return pending


def publish_checkpoint(pending: Path, output: Path, step: int, world: int,
                       keep: int | None = None) -> list[int]:
    """Validate and atomically publish the new state, then remove older complete saves."""
    if keep is not None and (isinstance(keep, bool) or not isinstance(keep, int) or keep < 1):
        raise ValueError("save_total_limit must be a positive integer")
    if pending.parent != output or pending.name != f".checkpoint-{step}.pending":
        raise ValueError("Unexpected checkpoint staging directory")
    validate_checkpoint(pending, step, world)
    previous = []
    for path in output.iterdir():
        match = _NAME.fullmatch(path.name)
        if not match or path.is_symlink() or not (path / "trainer.json").is_file():
            continue
        number = int(match[1])
        if number >= step:
            raise ValueError("New checkpoint must be newer than every published checkpoint")
        validate_checkpoint(path, number, world)
        previous.append((number, path))
    pending.rename(output / f"checkpoint-{step}")
    removed = []
    if keep is not None:
        for number, path in sorted(previous)[:max(0, len(previous) + 1 - keep)]:
            _remove(path, output)
            removed.append(number)
    return removed
