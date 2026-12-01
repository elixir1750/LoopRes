import json
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts.checkpointing import prepare_checkpoint, publish_checkpoint, validate_checkpoint


def complete(path, step, world=2):
    (path / "state").mkdir(parents=True)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    (path / "model.safetensors").write_bytes(b"model")
    (path / "state/.metadata").write_bytes(b"metadata")
    (path / "state/__0_0.distcp").write_bytes(b"model and optimizer")
    for rank in range(world):
        (path / f"state/rng-{rank}.pt").write_bytes(b"rng")
    (path / "trainer.json").write_text(json.dumps(dict(step=step, alignment=dict(world=world))))
    return path


def test_new_complete_save_replaces_previous_and_leaves_other_files(tmp_path):
    old = complete(tmp_path / "checkpoint-1000", 1000)
    (tmp_path / "train-metrics.jsonl").write_text("metrics")
    pending = complete(tmp_path / ".checkpoint-2000.pending", 2000)
    assert publish_checkpoint(pending, tmp_path, 2000, 2, 1) == [1000]
    assert not old.exists() and not pending.exists()
    validate_checkpoint(tmp_path / "checkpoint-2000", 2000, 2)
    assert (tmp_path / "train-metrics.jsonl").read_text() == "metrics"


def test_incomplete_new_save_preserves_previous_recovery(tmp_path):
    old = complete(tmp_path / "checkpoint-1000", 1000)
    pending = complete(tmp_path / ".checkpoint-2000.pending", 2000)
    (pending / "state/rng-1.pt").unlink()
    with pytest.raises(ValueError):
        publish_checkpoint(pending, tmp_path, 2000, 2, 1)
    validate_checkpoint(old, 1000, 2)
    assert not (tmp_path / "checkpoint-2000").exists()


def test_interrupted_staging_is_recreated_with_valid_recovery(tmp_path):
    old = complete(tmp_path / "checkpoint-1000", 1000)
    pending = tmp_path / ".checkpoint-2000.pending"
    pending.mkdir(); (pending / "partial").write_text("failed write")
    assert prepare_checkpoint(tmp_path, 2000, 2) == pending
    assert list(pending.iterdir()) == []
    validate_checkpoint(old, 1000, 2)


def test_no_recovery_refuses_to_discard_partial_state(tmp_path):
    pending = tmp_path / ".checkpoint-1000.pending"; pending.mkdir()
    with pytest.raises(FileExistsError):
        prepare_checkpoint(tmp_path, 1000, 2)
    assert pending.exists()


def test_deletion_error_keeps_new_complete_checkpoint(tmp_path):
    old = complete(tmp_path / "checkpoint-1000", 1000)
    pending = complete(tmp_path / ".checkpoint-2000.pending", 2000)
    with patch("scripts.checkpointing.shutil.rmtree", side_effect=OSError("delete failed")):
        with pytest.raises(OSError):
            publish_checkpoint(pending, tmp_path, 2000, 2, 1)
    validate_checkpoint(old, 1000, 2)
    validate_checkpoint(tmp_path / "checkpoint-2000", 2000, 2)


def test_sharded_weights_must_all_exist_before_publication(tmp_path):
    old = complete(tmp_path / "checkpoint-1000", 1000)
    pending = complete(tmp_path / ".checkpoint-2000.pending", 2000)
    (pending / "model.safetensors").unlink()
    (pending / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={"a":"part1.safetensors","b":"part2.safetensors"})))
    (pending / "part1.safetensors").write_bytes(b"part one")
    with pytest.raises(ValueError):publish_checkpoint(pending, tmp_path, 2000, 2, 1)
    validate_checkpoint(old, 1000, 2)
    (pending / "part2.safetensors").write_bytes(b"part two")
    publish_checkpoint(pending, tmp_path, 2000, 2, 1)
    assert not old.exists()


def test_without_retention_option_existing_runs_keep_both(tmp_path):
    complete(tmp_path / "checkpoint-1000", 1000)
    pending = complete(tmp_path / ".checkpoint-2000.pending", 2000)
    assert publish_checkpoint(pending, tmp_path, 2000, 2) == []
    assert (tmp_path / "checkpoint-1000").is_dir()


def test_older_new_save_cannot_delete_newer_checkpoint(tmp_path):
    old = complete(tmp_path / "checkpoint-2000", 2000)
    pending = complete(tmp_path / ".checkpoint-1000.pending", 1000)
    with pytest.raises(ValueError):publish_checkpoint(pending, tmp_path, 1000, 2, 1)
    validate_checkpoint(old, 2000, 2)
