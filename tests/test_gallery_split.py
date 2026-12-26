import copy
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import gallery
from app.gallery import Gallery


class GallerySplitTests(unittest.TestCase):
    def setUp(self):
        local = patch("app.nas_io._writer_url", return_value=None)
        local.start()
        self.addCleanup(local.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gallery = Gallery(self.root)
        self.source = self.seed("src-00", ["a.txt", "b.txt", "c.txt"])

    def seed(self, name, files):
        slug = self.gallery.create_person(name)
        entry = self.gallery._cache[slug]
        entry["files"] = files
        entry["emb"] = np.array([[i] * 512 for i in range(len(files))], dtype=np.float32)
        entry["sources"] = {f: {"index": i} for i, f in enumerate(files)}
        entry["last_seen"] = 42.0
        for f in files:
            (self.gallery.persons_dir / slug / f).write_text(f"{slug}/{f}")
        self.gallery._persist(slug)
        return slug

    def snapshot(self, g):
        cache = {s: {**e, "emb": e["emb"].tolist()} for s, e in g._cache.items()}
        tree = {p.relative_to(g.persons_dir): p.read_bytes() if p.is_file() else None
                for p in g.persons_dir.rglob("*")}
        return copy.deepcopy(cache), tree

    def assert_durable(self, expected):
        self.assertEqual(list(self.root.glob(".faceid-transactions/*")), [])
        self.assertEqual(self.snapshot(self.gallery), expected)
        self.assertEqual(self.snapshot(Gallery(self.root)), expected)

    @contextmanager
    def single_lock(self):
        # Fail immediately on nested acquisition instead of hanging the test.
        lock = threading.Lock()
        with patch.object(self.gallery, "_lock") as guard:
            guard.__enter__.side_effect = lambda: self.assertTrue(lock.acquire(blocking=False))
            guard.__exit__.side_effect = lambda *_: lock.release()
            yield
            self.assertEqual(guard.__enter__.call_count, 1)
            self.assertFalse(lock.locked())

    def test_same_and_existing_name_never_move_or_overwrite(self):
        other = self.seed("dst-00", ["a.txt"])
        self.gallery.rename(other, "dst-01")
        before = self.snapshot(self.gallery)
        for name, slug in ((" SRC-00 ", self.source), ("ＤＳＴ-01", other)):
            with self.subTest(name=name):
                result = self.gallery.split_person(self.source, ["a.txt", "a.txt"], name)
                self.assertEqual(result, (slug, 0))
                self.assert_durable(before)

    def test_no_selection_or_missing_source_does_not_create_a_person(self):
        before = self.snapshot(self.gallery)
        self.assertEqual(self.gallery.split_person(self.source, ["missing"], "dst-00"),
                         (self.source, 0))
        with self.assertRaises(KeyError):
            self.gallery.split_person("missing", ["a.txt"], "dst-00")
        self.assert_durable(before)

    def test_storage_guard_can_block_split_before_staging(self):
        g = self.gallery
        before = self.snapshot(g)
        with patch.object(g, "storage_guard", side_effect=OSError("storage unavailable")):
            with self.assertRaisesRegex(OSError, "storage unavailable"):
                g.split_person(self.source, ["a.txt"], "dst-00")
        self.assert_durable(before)

    def test_transaction_rechecks_destination_before_claiming_it(self):
        g = self.gallery
        occupied = g.persons_dir / "dst-00"
        occupied.mkdir()
        (occupied / "a.txt").write_text("unrelated")
        before = self.snapshot(g)
        # Simulate a slug that became occupied after name resolution.
        with patch.object(g, "_person_slug_locked", return_value=occupied.name):
            with self.assertRaises(FileExistsError):
                g.split_person(self.source, ["a.txt"], "dst-00")
        self.assert_durable(before)

    def test_new_name_with_slug_collision_moves_each_selection_once(self):
        g = self.gallery
        with self.single_lock():
            files = ["c.txt", "missing", "a.txt", "c.txt"]
            slug, moved = g.split_person(self.source, files, "src-00!")
        self.assertNotEqual(slug, self.source)
        self.assertEqual(moved, 2)
        self.assertNotEqual(g.person_uuid(slug), g.person_uuid(self.source))
        self.assertEqual(g.create_person("SRC-00!"), slug)
        src, dst = g._cache[self.source], g._cache[slug]
        self.assertEqual(src["files"], ["b.txt"])
        self.assertEqual(src["sources"], {"b.txt": {"index": 1}})
        self.assertEqual(src["emb"].tolist(), [[1] * 512])
        self.assertEqual(dst["files"], ["c.txt", "a.txt"])
        self.assertEqual(dst["sources"], {"c.txt": {"index": 2}, "a.txt": {"index": 0}})
        self.assertEqual(dst["emb"].tolist(), [[2] * 512, [0] * 512])
        self.assertEqual(dst["last_seen"], 42.0)
        for f in dst["files"]:
            self.assertEqual((g.persons_dir / slug / f).read_text(), f"{self.source}/{f}")
            self.assertFalse((g.persons_dir / self.source / f).exists())
        self.assert_durable(self.snapshot(g))

    def test_failed_second_move_rolls_back_only_the_new_destination(self):
        g = self.gallery
        occupied = g.persons_dir / "dst-00"
        occupied.mkdir()
        (occupied / "a.txt").write_text("unrelated")
        before = self.snapshot(g)
        rename = gallery.rename_pinned

        def fail_second(src, dst, guard):
            if src.name == "b.txt":
                self.assertNotEqual(dst.parent, occupied)
                self.assertTrue((dst.parent / "a.txt").exists())
                raise OSError("synthetic move failure")
            rename(src, dst, guard)

        with patch.object(gallery, "rename_pinned", fail_second), self.single_lock():
            with self.assertRaisesRegex(OSError, "synthetic move failure"):
                g.split_person(self.source, ["a.txt", "b.txt"], "dst-00")
        self.assert_durable(before)

    def test_failed_destination_write_restores_persisted_source(self):
        g = self.gallery
        before = self.snapshot(g)
        rename = gallery.rename_pinned

        def fail_metadata(src, dst, guard):
            if dst == g.persons_dir / "dst-00" / "meta.json":
                meta = json.loads((g.persons_dir / self.source / "meta.json").read_text())
                self.assertEqual(meta["files"], ["b.txt", "c.txt"])
                raise OSError("synthetic write failure")
            rename(src, dst, guard)

        with patch.object(gallery, "rename_pinned", fail_metadata):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                g.split_person(self.source, ["a.txt"], "dst-00")
        self.assert_durable(before)

    def test_interrupted_split_recovers_after_both_writes(self):
        g = self.gallery
        before = self.snapshot(g)
        with patch.object(g, "_finish_person_transaction", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                g.split_person(self.source, ["b.txt"], "dst-00")
        journal = next(self.root.glob(".faceid-transactions/*/journal.json"))
        records = json.loads(journal.read_text())["records"]
        self.assertEqual(records, [
            {"slug": self.source, "existed": True, "created_by_operation": False},
            {"slug": "dst-00", "existed": False, "created_by_operation": True},
        ])
        self.gallery = Gallery(self.root)
        self.assert_durable(before)

    def test_legacy_split_journal_preserves_existing_destination(self):
        g = self.gallery
        other = self.seed("dst-00", ["a.txt"])
        before = self.snapshot(g)
        tx = g._begin_person_transaction([self.source, other], "split")
        payload = json.loads((tx / "journal.json").read_text())
        payload["records"][1]["created_by_operation"] = True
        g._write_transaction_journal(tx, payload)
        (g.persons_dir / other / "a.txt").write_text("interrupted move")
        self.gallery = Gallery(self.root)
        self.assert_durable(before)

    def test_missing_source_backup_keeps_current_data_and_journal(self):
        g = self.gallery
        before = self.snapshot(g)
        tx = g._begin_person_transaction([self.source], "split")
        (tx / "persons" / self.source).rename(tx / "unavailable")
        with self.assertRaises(FileNotFoundError):
            g._rollback_person_transaction(tx)
        self.assertEqual(self.snapshot(g), before)
        self.assertTrue((tx / "journal.json").exists())


if __name__ == "__main__":
    unittest.main()
