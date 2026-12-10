from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

import main


def test_materialize_run_flattens_single_archive_root(tmp_path: Path):
    archive_path = tmp_path / "run.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("run/", "")
        archive.writestr("run/index.json", json.dumps({"examples": {}, "layers": {}}))
        archive.writestr("run/trajectories/example.safetensors", b"tensor")

    with patch.object(main, "ROOT", tmp_path / "checkout"):
        extracted = main.materialize_run(archive_path)

    assert extracted == tmp_path / "checkout" / "dataset" / "run"
    assert json.loads((extracted / "index.json").read_text())["examples"] == {}
    assert (extracted / "trajectories" / "example.safetensors").read_bytes() == b"tensor"


def test_materialize_run_rejects_path_traversal(tmp_path: Path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("run/index.json", "{}")
        archive.writestr("run/../outside.txt", "not allowed")

    with patch.object(main, "ROOT", tmp_path / "checkout"):
        with pytest.raises(ValueError, match="Unsafe archive member"):
            main.materialize_run(archive_path)
    assert not (tmp_path / "outside.txt").exists()


def test_collect_uses_standalone_output_argument(monkeypatch, tmp_path: Path):
    commands = []
    monkeypatch.setattr(main, "research_python", lambda *args, **kwargs: commands.append(args))
    args = main.build_parser().parse_args([
        "collect", "--model", "model", "--lens", "lens", "--input", "input.jsonl",
        "--layers", "0,1", "--output", str(tmp_path / "collection"),
    ])

    output = main.collect(args)

    assert output == tmp_path / "collection"
    assert commands[0][-4:] == ("--top-k", "20", "--seed", "2026")
