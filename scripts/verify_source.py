"""Verify every source file from the original data-generation project."""
from pathlib import Path
import hashlib
import json
import os

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "metadata/source_manifest.json").read_text())
for record in manifest["files"]:
    path = root / record["path"]
    if record.get("type") == "symlink":
        assert path.is_symlink() and os.readlink(path) == record["target"], path
    else:
        assert path.is_file(), path
        assert path.stat().st_size == record["bytes"], path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
print(f"Verified {manifest['regular_file_count']} source files and all recorded symlinks.")
