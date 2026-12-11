"""Fetch pinned benchmark inputs. Local datasets are excluded from Git."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data-sources.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, source in manifest.items():
        filename = args.output / name
        if not filename.exists():
            temporary = filename.with_suffix(".part")
            try:
                with urlopen(source["url"], timeout=90) as stream, temporary.open("wb") as target:
                    while block := stream.read(2**20):
                        target.write(block)
                if checksum(temporary) != source["sha256"]:
                    raise ValueError(f"download checksum mismatch: {name}")
                temporary.replace(filename)
            finally:
                temporary.unlink(missing_ok=True)
        if checksum(filename) != source["sha256"]:
            raise ValueError(f"existing data checksum mismatch: {name}")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
