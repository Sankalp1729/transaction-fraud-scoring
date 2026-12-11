"""Verify locally produced model bytes against their adjacent SHA-256 manifest."""

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

import joblib


class ModelIntegrityError(ValueError):
    """The model is absent or its bytes do not match its trusted manifest."""


def manifest_path(model):
    return model.with_name(model.name + ".sha256")


def write_manifest(model):
    checksum = sha256(model.read_bytes()).hexdigest()
    manifest_path(model).write_text(f"{checksum}  {model.name}\n", encoding="utf-8")
    return checksum


def verified_bytes(model):
    try:
        record = manifest_path(model).read_text(encoding="utf-8").strip()
        expected, name = record.split("  ", 1)
        if name != model.name or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("Invalid model manifest")
        artifact = model.read_bytes()
    except (OSError, ValueError) as error:
        raise ModelIntegrityError("Missing model or invalid integrity manifest.") from error
    if sha256(artifact).hexdigest() != expected:
        raise ModelIntegrityError("Model SHA-256 does not match its manifest.")
    return artifact


@lru_cache(maxsize=4)
def _deserialize(artifact):
    return joblib.load(BytesIO(artifact))


def load_model(model):
    return _deserialize(verified_bytes(model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a SHA-256 manifest for a trusted locally trained model.")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(write_manifest(args.model))
