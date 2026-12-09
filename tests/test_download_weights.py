"""scripts/download_weights.py: a file with the wrong checksum is never kept. No network needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import download_weights as dw


def test_checksum_mismatch_discards_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, "ROOT", tmp_path)
    monkeypatch.setitem(dw.WEIGHTS, "fake", {"dest": "weights/fake.onnx", "url": "http://example.invalid/x",
                                             "sha256": "0" * 64})
    monkeypatch.setattr(dw, "download", lambda url, to: Path(to).write_bytes(b"tampered"))
    assert dw.fetch("fake") is False
    assert not (tmp_path / "weights" / "fake.onnx").exists()
