"""Verify the published research snapshot using Python's standard library."""

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "ARCHIVE_SHA256.txt"
MANIFEST_SHA256 = "0252bda0fed2a1af87c0065f668354e1d37374737c8effea6c29e12275fc13ac"


def verify(root):
    nested = root / "experiments"
    if (nested / MANIFEST).is_file():
        root = nested
    try:
        manifest = (root / MANIFEST).read_bytes()
    except OSError as exc:
        print(f"Cannot read snapshot manifest: {exc}", file=sys.stderr)
        return 1
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        print(f"Snapshot manifest checksum mismatch: {MANIFEST}", file=sys.stderr)
        return 1

    entries = manifest.decode("utf-8").splitlines()
    failures = 0
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = root / name
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            print(f"Cannot read {name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        if actual != expected:
            print(f"Checksum mismatch: {path.relative_to(root)}", file=sys.stderr)
            failures += 1
    if failures:
        print(f"{failures} of {len(entries)} snapshot files failed verification.", file=sys.stderr)
        return 1
    print(f"Verified {len(entries)} snapshot files and the SHA-256 manifest.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository or snapshot root (default: repository root)")
    sys.exit(verify(parser.parse_args().root))
