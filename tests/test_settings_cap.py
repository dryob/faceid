"""Exercise both settings routes without starting a service or loading a gallery."""
import json
import os
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
CAP = "max_faces_per_person"


class HTTPError(Exception):
    pass


def settings_routes(package_dir, config, gallery, root):
    routes = {}

    def register(method):
        def route(path):
            def decorate(fn):
                routes[method, path] = fn
                return fn
            return decorate
        return route

    app = SimpleNamespace(get=register("GET"), post=register("POST"),
                          delete=register("DELETE"), mount=Mock())
    package = ModuleType("_settings_test")
    package.__path__ = [str(package_dir)]
    storage = Mock()
    storage.atomic_write_text_pinned.side_effect = lambda path, text, guard: path.write_text(text)
    stubs = {
        package.__name__: package, "_settings_test.engine": Mock(),
        "_settings_test.logbuffer": Mock(), "_settings_test.backup_util": Mock(),
        "_settings_test.nas_io": storage, "cv2": Mock(), "numpy": Mock(),
        "pydantic": SimpleNamespace(BaseModel=object),
        "fastapi": SimpleNamespace(FastAPI=Mock(return_value=app), HTTPException=HTTPError,
                                   Request=object, Response=object, UploadFile=object),
        "fastapi.responses": Mock(), "fastapi.staticfiles": Mock(),
    }
    with patch.dict(sys.modules, stubs):
        web = import_module("_settings_test.webui")
        processor = SimpleNamespace(frigate=None, _announced=set())
        web.build_app({"faceid": config}, None, gallery, processor, root, root)
    return routes["GET", "/api/settings"], routes["POST", "/api/settings"]


class SettingsCases:
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(root)))
        self.overlay = root / "settings.json"
        self.config = {CAP: 40, "trimmed_keep": 10}
        self.calls = []

        def enforce():
            self.calls.append((self.gallery.max_per_person, self.gallery.trimmed_keep))
            return 3

        self.gallery = SimpleNamespace(max_per_person=40, trimmed_keep=10, enforce_cap_all=enforce)
        self.get, self.post = settings_routes(self.package_dir, self.config, self.gallery, root)

    def assert_cap(self, result, cap):
        self.assertEqual(result["applied"][CAP], cap)
        self.assertEqual(self.get()[CAP], cap)
        self.assertEqual(self.gallery.max_per_person, cap)
        self.assertEqual(json.loads(self.overlay.read_text())[CAP], cap)

    def test_routine_save_keeps_unlimited(self):
        self.config[CAP] = self.gallery.max_per_person = 0
        current = self.get()
        result = self.post({CAP: current[CAP], "trimmed_keep": current["trimmed_keep"],
                            "match_threshold": 0.6})
        self.assert_cap(result, 0)
        self.assertEqual(self.get()["thresholds"]["match_threshold"], 0.6)
        self.assertEqual(result["trimmed"], 0)
        self.assertEqual(self.calls, [])

    def test_omitted_unchanged_raised_and_disabled_never_enforce(self):
        result = self.post({"trimmed_keep": 12})
        self.assertNotIn(CAP, result["applied"])
        self.assertEqual(result["trimmed"], 0)
        self.assertEqual(self.gallery.max_per_person, 40)
        for cap in (40, 60, 0, "0"):
            result = self.post({CAP: cap})
            self.assert_cap(result, int(cap))
            self.assertEqual(result["trimmed"], 0)
        self.assertEqual(self.gallery.trimmed_keep, 12)
        self.assertEqual(self.calls, [])

    def test_tightening_uses_new_retention_once(self):
        result = self.post({CAP: 20, "trimmed_keep": 17})
        self.assert_cap(result, 20)
        self.assertEqual(result["trimmed"], 3)
        self.assertEqual(self.calls, [(20, 17)])
        self.assertEqual(self.post({CAP: 20})["trimmed"], 0)
        self.assertEqual(json.loads(self.overlay.read_text())["trimmed_keep"], 17)
        self.assertEqual(self.calls, [(20, 17)])

    def test_unlimited_to_finite_and_positive_bounds(self):
        self.config[CAP] = self.gallery.max_per_person = 0
        self.assert_cap(self.post({CAP: 101, "trimmed_keep": 0}), 100)
        self.assert_cap(self.post({CAP: 1}), 5)
        self.assert_cap(self.post({CAP: 4}), 5)
        self.assertEqual(self.calls, [(100, 0), (5, 0)])

    def test_invalid_values_do_not_apply_or_trim(self):
        for key in (CAP, "trimmed_keep"):
            for value in ("", "invalid", None, False, -1, 6.5):
                with self.subTest(key=key, value=value):
                    body = {CAP: 15, "trimmed_keep": 12}
                    body[key] = value
                    with self.assertRaises(HTTPError) as error:
                        self.post(body)
                    self.assertEqual(error.exception.args[0], 400)
        self.assertEqual(self.config, {CAP: 40, "trimmed_keep": 10})
        self.assertEqual(self.calls, [])
        self.assertFalse(self.overlay.exists())


class StandaloneSettingsTests(SettingsCases, unittest.TestCase):
    package_dir = ROOT / "app"


class AddonSettingsTests(SettingsCases, unittest.TestCase):
    package_dir = ROOT / "faceid-addon/app"


if __name__ == "__main__":
    unittest.main()
