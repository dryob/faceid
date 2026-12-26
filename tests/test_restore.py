"""Exercise both restore routes with synthetic metadata and no service or engine."""
import asyncio
import io
import json
import sys
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import DEFAULT, AsyncMock, Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def empty_vectors():
    buf = io.BytesIO()
    np.save(buf, np.zeros((0, 512), dtype=np.float32))
    return buf.getvalue()


def anchor(group):
    return json.dumps({"embedding": [1] + [0] * 511, "group": group}).encode()


NEW = {"persons/slot/meta.json": b'{"name":"v2","files":[],"person_uuid":"slot-2"}',
       "persons/slot/embeddings.npy": empty_vectors(), "ignored/item.json": anchor("new")}


class HTTPError(Exception):
    pass


class Routes:
    """Capture the actual decorated handler, without starting FastAPI."""
    def __init__(self, title):
        self.routes = {}

    def mount(self, *args, **kwargs):
        pass

    def post(self, path):
        def register(fn):
            self.routes[path] = fn
            return fn
        return register

    get = delete = post


def load_webui(package_dir):
    package = ModuleType("_restore_test")
    package.__path__ = [str(package_dir)]
    stubs = {
        package.__name__: package,
        "_restore_test.engine": Mock(),
        "cv2": Mock(), "pydantic": SimpleNamespace(BaseModel=object),
        "fastapi": SimpleNamespace(FastAPI=Routes, HTTPException=HTTPError, Request=object,
                                   Response=object, UploadFile=object),
        "fastapi.responses": Mock(), "fastapi.staticfiles": Mock(),
    }
    with patch.dict(sys.modules, stubs):
        webui = import_module("_restore_test.webui")
        if hasattr(package, "nas_io"):
            # Exercise pinned operations on temporary files only.
            package.nas_io._writer_url = lambda: None
            package.nas_io._fd_mount_id = lambda fd: 1
        return webui, import_module("_restore_test.gallery").Gallery


def archive(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in entries.items():
            member = tarfile.TarInfo(name)
            if data is None:
                member.type = tarfile.DIRTYPE
            elif isinstance(data, str):
                member.type, member.linkname = tarfile.SYMTYPE, data
            else:
                member.size = len(data)
            tar.addfile(member, io.BytesIO(data) if member.isfile() else None)
    return buf.getvalue()


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
            for p in root.rglob("*")}


class RestoreCases:
    @classmethod
    def setUpClass(cls):
        cls.web, cls.Gallery = load_webui(cls.package_dir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gallery = self.Gallery(self.root)
        self.gallery.create_person("slot")
        self.gallery.create_person("stale")
        (self.root / "unrelated.json").write_bytes(b'{"v":1}\n')
        (self.root / "ignored/item.json").write_bytes(anchor("old"))
        (self.root / "ignored/empty").mkdir()
        self.gallery.reload()
        self.gallery.reload = Mock(wraps=self.gallery.reload)
        self.before = snapshot(self.root)
        self.guard = Mock(side_effect=self.guard_data)
        options = {"storage_guard": self.guard} if self.pinned else {}
        app = self.web.build_app({"faceid": {}}, None, self.gallery,
                                 SimpleNamespace(frigate=None), self.root, self.root, **options)
        self.handler = app.routes["/api/restore"]

    def guard_data(self, *, data):
        self.assertTrue(data.is_relative_to(self.root))
        return {"mnt_id": 1}

    def restore(self, raw, **kwargs):
        upload = SimpleNamespace(read=AsyncMock(return_value=raw))
        return asyncio.run(self.handler(upload, **kwargs))

    def patch_io(self, pinned_name, local_name, inject):
        module, name = (self.web, pinned_name) if self.pinned else (Path, local_name)
        original = getattr(module, name)

        def operation(path, value, *guard):
            if self.pinned:
                self.assertEqual(guard, (self.guard,))
            return inject(path, value, lambda: original(path, value, *guard))

        return patch.object(module, name, operation)

    def test_replace(self):
        result = self.restore(archive({**NEW, "./persons/slot/nested": None,
                                       "ignored/empty-dir": None, "persons/link": "../ignored"}))
        self.assertEqual(result, {"restored_files": 3, "mode": "replace", "persons": 1})
        self.assertEqual(self.gallery.persons()["slot"]["name"], "v2")
        self.assertEqual(snapshot(self.root), {
            **NEW, "persons": None, "persons/slot": None, "unknowns": None,
            "persons/slot/nested": None, "ignored": None, "ignored/empty-dir": None,
            "unrelated.json": self.before["unrelated.json"],
        })
        self.gallery.reload.assert_called_once_with()

    def test_empty_backup_and_omitted_root(self):
        for entries in ({}, {"ignored": None}, {"persons": None}, {"persons": None, "ignored": None}):
            with self.subTest(entries=entries):
                result = self.restore(archive(entries))
                self.assertEqual(result, {"restored_files": 0, "mode": "replace", "persons": 0})
                self.assertEqual(snapshot(self.root), {
                    "persons": None, "ignored": None, "unknowns": None,
                    "unrelated.json": self.before["unrelated.json"]})

    def test_files_only_with_one_root(self):
        # Older metadata can lack optional fields, including person_uuid.
        result = self.restore(archive({"./persons/slot/meta.json": b"{}",
                                       "persons/slot/embeddings.npy": NEW["persons/slot/embeddings.npy"]}))
        self.assertEqual(result, {"restored_files": 2, "mode": "replace", "persons": 1})
        self.assertEqual(self.gallery.persons()["slot"]["name"], "slot")
        self.assertFalse(any((self.root / "ignored").iterdir()))
        result = self.restore(archive({"ignored/item.json": anchor("new")}))
        self.assertEqual(result, {"restored_files": 1, "mode": "replace", "persons": 0})
        self.assertFalse(any((self.root / "persons").iterdir()))

    def test_incomplete_person_rejected_before_any_switch(self):
        meta = NEW["persons/slot/meta.json"]
        vectors = NEW["persons/slot/embeddings.npy"]
        for partial in ({"meta.json": meta}, {"embeddings.npy": vectors},
                        {"": None}, {"nested/file": b"data"},
                        {"meta.json": meta, "embeddings.npy": None}):
            with self.subTest(files=list(partial)):
                entries = {f"./persons/partial/{name}": data for name, data in partial.items()}
                move = Mock(side_effect=AssertionError("live switch before validation"))
                with self.patch_io("rename_pinned", "rename", move):
                    with self.assertRaises(HTTPError) as error:
                        self.restore(archive({**NEW, **entries}))
                self.assertEqual(error.exception.args[0], 400)
                move.assert_not_called()
                self.gallery.reload.assert_not_called()
                self.assertEqual(snapshot(self.root), self.before)
                self.assertEqual(set(self.gallery.persons()), {"slot", "stale"})

    def test_round_trip_generated_backup(self):
        raw = self.web.build_backup_gz(self.root)
        (self.root / "persons/stale/meta.json").unlink()
        (self.root / "ignored/empty").rmdir()
        self.assertEqual(self.restore(raw)["restored_files"], 5)
        self.assertEqual(snapshot(self.root), self.before)

    def test_merge_skips_existing_files(self):
        extra = {"ignored/added.json": anchor("extra"), "persons/slot/extra": b"data"}
        result = self.restore(archive({"persons/slot/meta.json": NEW["persons/slot/meta.json"],
                                       "ignored/item.json": anchor("new"), **extra}), merge=True)
        self.assertEqual(result, {"restored_files": 2, "mode": "merge", "persons": 2})
        self.assertEqual(snapshot(self.root), {**self.before, **extra})
        self.gallery.reload.assert_called_once_with()

    def test_rejects_bad_upload_and_unsafe_paths_before_writing(self):
        for raw in (b"invalid", archive({**NEW, "persons/../other": b"{}"}),
                    archive({"/ignored/item": b"{}"}), archive({"other/item": b"{}"})):
            with self.assertRaises(HTTPError) as error:
                self.restore(raw)
            self.assertEqual(error.exception.args[0], 400)
            self.assertEqual(snapshot(self.root), self.before)
        self.gallery.reload.assert_not_called()

    def test_late_member_read_failure(self):
        original = tarfile.TarFile.extractfile

        def extract(tar, member):
            if member.name == "ignored/item.json":
                raise tarfile.ReadError("late read")
            return original(tar, member)

        with patch.object(tarfile.TarFile, "extractfile", extract):
            with self.assertRaisesRegex(tarfile.ReadError, "late read"):
                self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), self.before)
        self.gallery.reload.assert_not_called()

    def test_staging_write_failure(self):
        def write(path, data, perform):
            self.assertTrue(path.is_relative_to(self.root))
            self.assertNotIn(path.relative_to(self.root).parts[0], ("persons", "ignored"))
            for name in NEW:
                self.assertEqual((self.root / name).read_bytes(), self.before[name])
            perform()
            if path.name == "item.json":
                # Staging must still allow another thread to use the gallery.
                self.assertEqual(set(pool.submit(self.gallery.persons).result(3)), {"slot", "stale"})
                raise OSError("late write")

        with ThreadPoolExecutor(1) as pool, self.patch_io("atomic_write_bytes_pinned", "write_bytes", write):
            with self.assertRaisesRegex(OSError, "late write"):
                self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), self.before)
        self.gallery.reload.assert_not_called()

    def check_waiting_writer(self, rollback):
        lock = self.gallery._lock
        attempted = Event()
        writer = None

        def can_lock():
            if not lock.acquire(blocking=False):
                return False
            lock.release()
            return True

        def write():
            available = can_lock()
            attempted.set()
            self.assertFalse(available, "writer entered while persons was absent")
            return self.gallery.create_person("writer")

        def check_locked():
            # Probe from another thread since the restoring thread can reenter.
            self.assertFalse(pool.submit(can_lock).result(3))
            self.assertFalse(writer.done())
            return DEFAULT

        def move(source, target, perform):
            nonlocal writer
            perform()
            if target.name == "old-persons":
                self.assertFalse(source.exists())
                writer = pool.submit(write)
                self.assertTrue(attempted.wait(3))
            check_locked()

        self.gallery.reload.side_effect = check_locked
        with ThreadPoolExecutor(2) as pool, self.patch_io("rename_pinned", "rename", move):
            if rollback:
                broken = {**NEW, "persons/slot/embeddings.npy": b"invalid npy"}
                with self.assertRaises(ValueError):
                    self.restore(archive(broken))
            else:
                self.assertEqual(self.restore(archive(NEW))["persons"], 1)
            self.assertEqual(writer.result(3), "writer")

        self.assertEqual(self.gallery.reload.call_count, 2 if rollback else 1)
        expected = {"slot", "stale", "writer"} if rollback else {"slot", "writer"}
        self.assertEqual(set(self.gallery.persons()), expected)
        self.gallery.reload.side_effect = None
        self.gallery.reload()  # The waiting writer's files also survived on disk.
        self.assertEqual(set(self.gallery.persons()), expected)
        self.assertEqual(self.gallery.persons()["slot"]["name"], "slot" if rollback else "v2")

    def test_writer_waits_for_replacement(self):
        self.check_waiting_writer(rollback=False)

    def test_writer_waits_for_rollback_and_reload(self):
        self.check_waiting_writer(rollback=True)

    def test_each_switch_failure_even_after_rename_took_effect(self):
        def move(source, target, perform):
            nonlocal calls
            calls += 1
            if calls == fail_at:
                if after:
                    perform()
                raise OSError("switch")
            return perform()

        for fail_at in range(1, 5):
            for after in (False, True):
                calls = 0
                with self.subTest(step=fail_at, after=after):
                    with self.patch_io("rename_pinned", "rename", move):
                        with self.assertRaisesRegex(OSError, "switch"):
                            self.restore(archive(NEW))
                    self.assertEqual(snapshot(self.root), self.before)
                    self.gallery.reload.assert_not_called()

    def test_reload_failure_restores_bytes_and_cache(self):
        seen = []

        def reload():
            self.Gallery.reload(self.gallery)
            seen.append({name: (self.root / name).read_bytes() for name in NEW})
            if len(seen) == 1:
                (self.root / "ignored/partial.json").write_bytes(b"{}")
                raise ValueError("reload")

        self.gallery.reload.side_effect = reload
        with self.assertRaisesRegex(ValueError, "reload"):
            self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), self.before)
        self.assertEqual(seen, [NEW, {name: self.before[name] for name in NEW}])
        self.assertEqual(set(self.gallery.persons()), {"slot", "stale"})
        self.assertEqual(self.gallery.persons()["slot"]["name"], "slot")

    def test_rollback_restores_absent_root(self):
        (self.root / "ignored/item.json").unlink()
        (self.root / "ignored/empty").rmdir()
        (self.root / "ignored").rmdir()
        before = snapshot(self.root)
        self.gallery.reload.side_effect = [ValueError("reload"), DEFAULT]
        with self.assertRaisesRegex(ValueError, "reload"):
            self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), before)

    def test_second_reload_failure_preserves_bytes_and_first_error(self):
        self.gallery.reload.side_effect = [ValueError("new gallery"), OSError("old gallery")]
        with self.assertLogs("faceid.web", level="ERROR"):
            with self.assertRaisesRegex(ValueError, "new gallery"):
                self.restore(archive(NEW))
        self.assertEqual(self.gallery.reload.call_count, 2)
        self.assertEqual(snapshot(self.root), self.before)

    def test_blocked_rollback_keeps_originals_and_restores_other_root(self):
        def move(source, target, perform):
            if target == self.root / "ignored":
                # Another writer has occupied the old location after it was moved aside.
                target.mkdir()
                (target / "busy.json").write_bytes(b"{}")
                raise OSError("destination busy")
            return perform()

        with self.patch_io("rename_pinned", "rename", move):
            with self.assertLogs("faceid.web", level="ERROR"):
                with self.assertRaisesRegex(OSError, "destination busy"):
                    self.restore(archive(NEW))
        self.assertEqual((self.root / "persons/slot/meta.json").read_bytes(),
                         self.before["persons/slot/meta.json"])
        self.assertEqual([p.read_bytes() for p in self.root.glob("*/old-ignored/item.json")],
                         [self.before["ignored/item.json"]])
        self.assertEqual((self.root / "ignored/busy.json").read_bytes(), b"{}")
        self.gallery.reload.assert_not_called()


class PinnedRestoreTests(RestoreCases, unittest.TestCase):
    package_dir = ROOT / "app"
    pinned = True

    def test_guard_rejects_staging(self):
        self.guard.side_effect = [self.guard_data(data=self.root), {"mnt_id": 2}]
        with self.assertRaises(OSError):
            self.restore(archive(NEW))
        self.guard.assert_called_with(data=self.root)
        self.assertEqual(snapshot(self.root), self.before)
        self.gallery.reload.assert_not_called()

    def test_guard_fails_after_switch(self):
        def guard(*, data):
            item = self.root / "ignored/item.json"
            if item.exists() and item.read_bytes() == NEW["ignored/item.json"]:
                self.guard.side_effect = self.guard_data
                raise OSError("guard refused")
            return self.guard_data(data=data)

        self.guard.side_effect = guard
        with self.assertRaisesRegex(OSError, "guard refused"):
            self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), self.before)
        self.gallery.reload.assert_not_called()

    def test_guard_fails_after_reload(self):
        def guard(*, data):
            if self.gallery.reload.called:
                self.guard.side_effect = self.guard_data
                raise OSError("storage changed")
            return self.guard_data(data=data)

        self.guard.side_effect = guard
        with self.assertRaisesRegex(OSError, "storage changed"):
            self.restore(archive(NEW))
        self.assertEqual(snapshot(self.root), self.before)
        self.assertEqual(self.gallery.reload.call_count, 2)


class AddonRestoreTests(RestoreCases, unittest.TestCase):
    package_dir = ROOT / "faceid-addon/app"
    pinned = False


if __name__ == "__main__":
    unittest.main()
