"""Fingerprints of the case set and the code.

The cloud notebook carries only the code and rebuilds the cases with the generator
(same seed); the data fingerprint proves the rebuilt cases are byte-for-byte the ones
this copy scores against. Results carry both fingerprints back for the importer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _hash(files: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def code_files(root: Path = ROOT) -> list[Path]:
    files = [p for p in (root / "bns").rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(files + [root / "cloud" / "run_cloud.py", root / "requirements.txt"])


def data_files(root: Path = ROOT) -> list[Path]:
    return sorted([root / "data" / "index.json", *(root / "data" / "cases").glob("P*.json")])


def code_hash(root: Path = ROOT) -> str:
    return _hash(code_files(root), root)


def data_hash(root: Path = ROOT) -> str:
    return _hash(data_files(root), root)
