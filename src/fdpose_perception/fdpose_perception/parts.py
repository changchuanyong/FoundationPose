"""Resolve a part profile from config/parts/<name>.json into absolute asset paths."""

import hashlib
import json
from pathlib import Path


REQUIRED_KEYS = ("mesh", "geometry", "mesh_units")
PATH_KEYS = ("weights", "mesh", "geometry")


def part_config_path(root, name):
    return Path(root) / "config" / "parts" / f"{name}.json"


def sha256_file(path):
    """Hash a model file in chunks so a 10 MB engine does not need one big read."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_part(root, name):
    """Return the profile for one part with relative asset paths resolved against root.

    Unknown keys are preserved so profiles can carry engine checksums and notes.
    """
    path = part_config_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(f"Part profile not found: {path}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_KEYS if not profile.get(key)]
    if missing:
        raise ValueError(f"Part profile {path} is missing: {', '.join(missing)}")
    for key in PATH_KEYS:
        value = profile.get(key)
        if value:
            profile[key] = str((Path(root) / value).resolve())
    profile["name"] = name
    profile["path"] = str(path)
    return profile
