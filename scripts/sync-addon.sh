#!/usr/bin/env bash
# Update shared sources only. Use --check for a read-only comparison.
# sync-addon.sha256 records the last common bytes. Review its changes alongside
# the source and add-on diff. Classify new paths manually before syncing.
set -euo pipefail
unset CDPATH
cd -- "$(dirname -- "$0")/.."
exec python3 -I -S -B - "$@" <<'PY'
import argparse
import ast
import hashlib
import re
import stat
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ADDON = Path("faceid-addon")
MANIFEST = Path("scripts/sync-addon.sha256")
# Separate storage APIs, input wiring, model location and dependency sets.
# folder_ingest.py itself is shared. Only the add-on starts it.
INDEPENDENT = {
    "app/backfill.py", "app/backup_util.py", "app/engine.py", "app/frigate_api.py",
    "app/gallery.py", "app/hires.py", "app/history.py", "app/main.py",
    "app/mqtt_listener.py", "app/webui.py", "requirements.txt",
}
STANDALONE = {"app/nas_io.py"}


def directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"expected a directory, refusing links: {path}")


def read_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"expected a regular file without links: {path}")
    return path.read_bytes()


def baseline(data):
    shared = {}
    for number, line in enumerate(data.decode("ascii").splitlines(), 1):
        digest, _, name = line.partition("  ")
        if not name or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid entry at {MANIFEST}:{number}")
        if name in shared:
            raise ValueError(f"duplicate entry in {MANIFEST}: {name}")
        if name in INDEPENDENT or name in STANDALONE:
            raise ValueError(f"protected path in {MANIFEST}: {name}")
        shared[name] = digest
    return shared


def snapshot(root, expected):
    # Compare names before using any manifest entry as a path. Neither build
    # context currently has subdirectories here other than generated caches.
    directory(root)
    found = {"CHANGELOG.md", "requirements.txt"}
    for folder in ("app", "static"):
        directory(root / folder)
        for path in (root / folder).iterdir():
            if path.name == "__pycache__" and stat.S_ISDIR(path.lstat().st_mode):
                continue
            found.add(f"{folder}/{path.name}")
    errors = [f"unclassified: {root / name}" for name in sorted(found - expected)]
    errors += [f"missing under {root}: {name}" for name in sorted(expected - found)]
    if errors:
        raise ValueError("\n".join(errors))
    return {name: read_file(root / name) for name in sorted(found)}


def check_imports(root, files):
    # Check both the standalone sources and the prospective add-on without
    # importing either. A shared module must not acquire a standalone-only import.
    trees = {
        Path(name).stem: ast.parse(data, filename=str(root / name))
        for name, data in files.items() if name.startswith("app/") and name.endswith(".py")
    }
    defined = {}
    for module, tree in trees.items():
        defined[module] = {
            node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        } | {
            target.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name)
        }
    errors = []
    for module, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level != 1:
                continue
            available = defined.get(node.module, ()) if node.module else trees
            for alias in node.names:
                if alias.name not in available:
                    errors.append(f"{root}/app/{module}.py: cannot import {alias.name} from .{node.module or ''}")
    if errors:
        raise ValueError("IMPORT CHECK FAILED:\n" + "\n".join(errors))


def publish(changes):
    # Finish all writes to temporary siblings before replacing any original.
    # Each rename is atomic. A retry after interruption skips already equal pairs.
    with ExitStack() as cleanup:
        staged = []
        for path, old, new in changes:
            directory(path.parent)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary = Path(tmp.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                tmp.write(new)
            temporary.chmod(stat.S_IMODE(path.lstat().st_mode))
            staged.append((temporary, path, old))
        for temporary, path, old in staged:
            if read_file(path) != old:
                raise ValueError(f"changed during sync: {path}")
            temporary.replace(path)
            print(f"Updated {path}")


def main():
    parser = argparse.ArgumentParser(description="Update reviewed shared add-on files.")
    parser.add_argument("--check", action="store_true", help="report pending updates without writing")
    args = parser.parse_args()
    directory(MANIFEST.parent)
    original = read_file(MANIFEST)
    shared = baseline(original)
    expected = INDEPENDENT | shared.keys()
    source = snapshot(Path("."), expected | STANDALONE)
    addon = snapshot(ADDON, expected)
    updates = {name: source[name] for name in shared if source[name] != addon[name]}
    conflicts = [f"add-on changed independently: {ADDON / name}" for name in updates
                 if hashlib.sha256(addon[name]).hexdigest() != shared[name]]
    if conflicts:
        raise ValueError("\n".join(conflicts) + "\nReview and reconcile manually before syncing.")
    check_imports(Path("."), source)
    check_imports(ADDON, addon | updates)
    # Advance the baseline last, including manually reconciled pairs.
    revised = "".join(f"{hashlib.sha256(source[name]).hexdigest()}  {name}\n"
                      for name in shared).encode("ascii")
    changes = [(ADDON / name, addon[name], data) for name, data in updates.items()]
    if revised != original:
        changes.append((MANIFEST, original, revised))
    if not changes:
        print("Shared add-on sources are in sync.")
    elif args.check:
        for path, _, _ in changes:
            print(f"Would update {path}")
        sys.exit(1)
    else:
        publish(changes)


try:
    main()
except (OSError, ValueError, SyntaxError) as error:
    sys.exit(f"sync-addon: {error}")
PY
