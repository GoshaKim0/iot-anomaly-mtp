"""A small file-based model registry.

Layout:
    models/
        v1/model.joblib     serialized AnomalyModel
        v1/metadata.json    training data window, metrics, threshold, author, date
        v2/...
        CURRENT             text file with the active version, e.g. "v2"

Promotion and rollback only rewrite CURRENT (atomic rename), so every running
API worker can pick up the new version without a restart.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

from .artifact import AnomalyModel


def registry_dir() -> Path:
    return Path(os.environ.get("MODEL_REGISTRY", "models"))


def list_versions(root: Path | None = None) -> list[str]:
    root = root or registry_dir()
    if not root.exists():
        return []
    vs = [p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()]
    return sorted(vs, key=lambda v: int(v[1:]))


def next_version(root: Path | None = None) -> str:
    vs = list_versions(root)
    return f"v{int(vs[-1][1:]) + 1}" if vs else "v1"


def save(model: AnomalyModel, root: Path | None = None) -> str:
    root = root or registry_dir()
    version = next_version(root)
    d = root / version
    d.mkdir(parents=True, exist_ok=False)
    model.metadata["version"] = version
    joblib.dump(model, d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps(model.metadata, indent=2, default=str))
    return version


def promote(version: str, root: Path | None = None) -> None:
    root = root or registry_dir()
    if version not in list_versions(root):
        raise ValueError(f"unknown version {version}")
    tmp = root / "CURRENT.tmp"
    tmp.write_text(version)
    os.replace(tmp, root / "CURRENT")  # atomic on POSIX


def current_version(root: Path | None = None) -> str | None:
    root = root or registry_dir()
    f = root / "CURRENT"
    return f.read_text().strip() if f.exists() else None


def load(version: str | None = None, root: Path | None = None) -> AnomalyModel:
    root = root or registry_dir()
    version = version or current_version(root)
    if not version:
        raise FileNotFoundError(f"no model promoted in {root}")
    return joblib.load(root / version / "model.joblib")
