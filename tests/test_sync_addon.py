"""Exercise the shell entry point against disposable, synthetic sources only."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = (Path(__file__).resolve().parents[1] / "scripts/sync-addon.sh").read_text()
MANIFEST = "scripts/sync-addon.sha256"
SHARED = (
    "CHANGELOG.md", "app/__init__.py", "app/analysis.py", "app/enroll.py",
    "app/folder_ingest.py", "app/logbuffer.py", "app/tools.py", "static/index.html",
)
INDEPENDENT = (
    "app/backfill.py", "app/backup_util.py", "app/engine.py", "app/frigate_api.py",
    "app/gallery.py", "app/hires.py", "app/history.py", "app/main.py",
    "app/mqtt_listener.py", "app/webui.py", "requirements.txt",
)


class SyncAddonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addon = self.root / "faceid-addon"
        self.manifest = self.root / MANIFEST
        self.manifest.parent.mkdir()
        for base, variant in ((self.root, "standalone"), (self.addon, "addon")):
            (base / "app").mkdir(parents=True)
            (base / "static").mkdir()
            for name in SHARED:
                (base / name).write_text(f"# shared {name}\n")
            for name in INDEPENDENT:
                (base / name).write_text(f"# {variant} {name}\n")
            (base / "app/__init__.py").write_text("raise AssertionError('source executed')\n")
        (self.root / "app/nas_io.py").write_text("def pinned(): pass\n")
        self.manifest.write_text(self.hashes())

    def hashes(self):
        return "".join(f"{hashlib.sha256((self.root / name).read_bytes()).hexdigest()}  {name}\n"
                       for name in SHARED)

    def snapshot(self):
        # Include inode and mtime so even redundant replacements are visible.
        result = {}
        for path in self.root.rglob("*"):
            info = path.lstat()
            name = str(path.relative_to(self.root))
            if path.is_symlink():
                result[name] = path.readlink()
            elif path.is_file():
                result[name] = info.st_ino, info.st_mtime_ns, info.st_mode, path.read_bytes()
        return result

    def invoke(self, *args, success=True, script=SCRIPT):
        # Both cwd and the script's $0 point inside this test's fresh tree.
        result = subprocess.run(
            ["bash", "-c", script, "scripts/sync-addon.sh", *args],
            cwd=self.root, env={"PATH": os.defpath}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def assert_refused(self, message, *args, script=SCRIPT):
        before = self.snapshot()
        self.assertIn(message, self.invoke(*args, success=False, script=script))
        self.assertEqual(before, self.snapshot())

    def test_check_and_repeated_shared_updates_preserve_variants_and_caches(self):
        cache = self.addon / "app/__pycache__"
        cache.mkdir()
        (cache / "marker").write_text("untouched")
        (self.addon / "unrelated.txt").write_text("addon only")
        self.invoke("--check")
        changed = ["app/folder_ingest.py", "static/index.html", "CHANGELOG.md"]
        for name in changed:
            (self.root / name).write_bytes(b"# revised\r\n")
        self.assert_refused("faceid-addon/app/folder_ingest.py", "--check")
        before = self.snapshot()
        self.invoke()
        after = self.snapshot()
        self.assertEqual(set(before), set(after))
        self.assertEqual({k for k in before if before[k] != after[k]},
                         {MANIFEST, *(f"faceid-addon/{name}" for name in changed)})
        self.assertEqual(self.manifest.read_text(), self.hashes())
        for name in SHARED:
            self.assertEqual((self.addon / name).read_bytes(), (self.root / name).read_bytes())
        self.invoke("--check")
        self.invoke()
        self.assertEqual(after, self.snapshot())
        (self.root / "app/folder_ingest.py").write_text("# second revision\n")
        self.invoke()
        self.assertEqual((self.addon / "app/folder_ingest.py").read_text(), "# second revision\n")

    def test_addon_only_and_two_sided_edits_block_all_writes(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        (self.addon / "static/index.html").write_text("independent")
        self.assert_refused("add-on changed independently: faceid-addon/static/index.html")
        (self.root / "static/index.html").write_text("different edit")
        self.assert_refused("add-on changed independently", "--check")
        self.assert_refused("add-on changed independently")

    def test_failure_writing_second_temporary_file_preserves_originals(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        (self.root / "static/index.html").write_bytes(b"x" * 2048)
        # Limit only the child process so the second write fails during staging.
        self.assert_refused("File too large", script="ulimit -f 1 || exit 2\n" + SCRIPT)

    def test_equal_edits_refresh_only_the_baseline(self):
        for base in (self.root, self.addon):
            (base / "app/tools.py").write_text("# reconciled\n")
        self.assert_refused(MANIFEST, "--check")
        before = self.snapshot()
        self.invoke()
        after = self.snapshot()
        self.assertEqual([k for k in before if before[k] != after[k]], [MANIFEST])
        self.invoke("--check")

    def test_unclassified_paths_and_missing_files_are_never_mirrored(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        for name in ("faceid-addon/app/extra.py", "faceid-addon/app/nas_io.py", "static/new.txt"):
            with self.subTest(name=name):
                path = self.root / name
                path.write_text("# unclassified\n")
                self.assert_refused(name)
                path.unlink()
        (self.addon / "app/tools.py").unlink()
        self.assert_refused("app/tools.py")

    def test_missing_protected_paths_are_not_recreated_or_ignored(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        (self.addon / "app/main.py").unlink()
        self.assert_refused("app/main.py")
        (self.root / "app/nas_io.py").unlink()
        self.assert_refused("app/nas_io.py")

    def test_links_cannot_redirect_writes(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        target = self.addon / "static/index.html"
        other = self.root / "other.txt"
        target.rename(other)
        target.symlink_to(other)
        self.assert_refused("faceid-addon/static/index.html")
        target.unlink()
        target.hardlink_to(other)
        self.assert_refused("faceid-addon/static/index.html")
        target.parent.rename(self.root / "other")
        target.parent.symlink_to(self.root / "other")
        self.assert_refused("faceid-addon/static")

    def test_manifest_cannot_opt_protected_or_external_paths_into_sync(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        original = self.manifest.read_text()
        for name in ("app/main.py", "requirements.txt", "app/nas_io.py", "../outside", "app/tools.py"):
            with self.subTest(name=name):
                self.manifest.write_text(original + f"{'0' * 64}  {name}\n")
                self.assert_refused(name)

    def test_validate_imports_in_both_prospective_trees_before_writing(self):
        (self.root / "CHANGELOG.md").write_text("pending")
        shared = self.root / "app/tools.py"
        shared.write_text("from .engine import absent\n")
        self.assert_refused("IMPORT CHECK FAILED")
        for statement in ("from .nas_io import pinned", "from . import nas_io"):
            with self.subTest(statement=statement):
                shared.write_text(statement + "\n")
                self.assert_refused("faceid-addon/app/tools.py")
        shared.write_text("from .analysis import added\n")
        (self.root / "app/analysis.py").write_text("def added(): pass\n")
        self.invoke()
        self.invoke("--check")


if __name__ == "__main__":
    unittest.main()
