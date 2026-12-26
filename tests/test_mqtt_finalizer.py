"""Exercise the listener's finalizer with an inert clock and in-memory sinks."""
import importlib.util
import json
import logging
from pathlib import Path
import queue
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch


def load_listener():
    # Load only the source under test, without importing the application or any
    # transport, image, engine or storage implementation.
    modules = {name: ModuleType(name) for name in (
        "paho", "paho.mqtt", "paho.mqtt.client", "requests",
        "fixture", "fixture.engine", "fixture.hires", "fixture.nas_io",
    )}
    modules["paho"].mqtt = modules["paho.mqtt"]
    mqtt = modules["paho.mqtt"].client = modules["paho.mqtt.client"]
    mqtt.MQTT_ERR_SUCCESS, mqtt.MQTT_ERR_NO_CONN, mqtt.MQTT_ERR_QUEUE_SIZE = 0, 4, 15
    engine = modules["fixture.engine"]
    engine.FaceEngine = engine.crop_face = engine.reject_reason = None
    hires = modules["fixture.hires"]
    hires.find_face_in_clip = hires.upgrade_face = None
    nas = modules["fixture.nas_io"]
    nas.mkdir_pinned = nas.atomic_write_text_pinned = None
    source = Path(__file__).resolve().parents[1] / "app" / "mqtt_listener.py"
    spec = importlib.util.spec_from_file_location("fixture.mqtt_listener", source)
    listener = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(listener)
    return listener


class StopLoop(BaseException):
    """End a finite number of iterations without starting a worker thread."""


def ended(camera="cam-a"):
    return dict(camera=camera, created=900, start_time=950, last_try=960,
                ended=True, best_person=None,
                best_unknown=dict(crop=object(), emb=object(), from_clip=True,
                                  guess=None, guess_score=0.1234))


class FinalizerTests(unittest.TestCase):
    def setUp(self):
        self.listener = load_listener()
        self.listener.time = SimpleNamespace(time=Mock(return_value=1000))
        self.gallery = Mock()
        self.gallery.persons.return_value = {}
        self.gallery.save_unknown.side_effect = lambda crop, emb, meta, **kw: meta["camera"]
        self.gallery.anonymous_person_uuid.side_effect = lambda uid: "opaque-" + uid
        self.processor = self.listener.EventProcessor(
            {"faceid": {}}, None, self.gallery, None)
        self.processor.client = Mock()
        self.processor.client.is_connected.return_value = True
        self.processor.client.publish.return_value = SimpleNamespace(rc=0)
        self.processor.ha_publisher = Mock()
        self.processor.history = Mock()

    def cycles(self, count=1):
        clock = self.listener.time
        clock.sleep = Mock(side_effect=[None] * count + [StopLoop])
        with self.assertRaises(StopLoop):
            self.processor._finalizer()
        self.assertEqual([call.args for call in clock.sleep.call_args_list],
                         [(5,)] * (count + 1))

    def assert_private(self, logs):
        for record in logs.records:
            self.assertIsNone(record.exc_info)
            self.assertNotIn("synthetic-id", record.getMessage())
            self.assertNotIn("synthetic-detail", record.getMessage())

    def observe(self, at, uuid):
        self.listener.time.time.return_value = at
        self.processor._publish_recognition(
            f"synthetic-{at}", {"camera": "cam-a", "observation_time": at},
            "unknown", 0.0, anonymous_person_uuid=uuid)

    def refresh_at(self, *times):
        for at in times:
            self.listener.time.time.return_value = at
            self.cycles()

    def fail_recent_at(self, at):
        attempts = []

        def publish(topic, payload, *, retain):
            if topic != "faceid/cam-a/recent":
                return True
            now = self.listener.time.time.return_value
            attempts.append((now, payload, retain))
            return now != at

        self.processor.ha_publisher.publish_topic.side_effect = publish
        return attempts

    def assert_observations(self, observations):
        p = self.processor
        expected = [dict(anonymous_person_uuid=uuid, camera="cam-a", last_seen=at)
                    for at, uuid in observations]
        events = [json.loads(c.args[1]) for c in p.client.publish.call_args_list
                  if c.args[0] == "faceid/event"]
        self.assertEqual(events, expected)
        self.assertEqual(p.ha_publisher.publish.call_args_list, [call(o) for o in expected])
        for topic in ("faceid/cam-a/person", "faceid/cam-a/attributes"):
            local = [(json.loads(c.args[1]), c.kwargs) for c in p.client.publish.call_args_list
                     if c.args[0] == topic]
            self.assertEqual(local, [(o, {"retain": True}) for o in expected])
            forwarded = [c for c in p.ha_publisher.publish_topic.call_args_list
                         if c.args[0] == topic]
            self.assertEqual(forwarded, [call(topic, o, retain=True) for o in expected])

    def test_recent_off_retries_after_both_windows_expire(self):
        p = self.processor
        observations = ((1000, "opaque-a"), (1050, "opaque-b"))
        for observation in observations:
            self.observe(*observation)
        self.refresh_at(1170)
        self.assertEqual(p.present["cam-a"], {"opaque-b": 1050})
        self.refresh_at(1171)
        self.assertEqual(p.present["cam-a"], {})
        self.refresh_at(1301, 1350)
        self.assertEqual(p.recent_seen["cam-a"], {"opaque-b": 1050})
        self.assertTrue(p._last_recent["cam-a"])

        attempts = self.fail_recent_at(1351)
        self.refresh_at(1351)
        self.assertTrue(p._last_recent["cam-a"])
        self.refresh_at(1356, 1361)
        self.assertEqual(attempts, [(1351, "OFF", True), (1356, "OFF", True)])
        self.assertFalse(p._last_recent["cam-a"])
        self.assert_observations(observations)

    def test_recent_on_retries_without_replaying_the_observation(self):
        p = self.processor
        self.listener.time.time.return_value = 995
        p._publish_presence("cam-a")
        attempts = self.fail_recent_at(1000)
        self.observe(1000, "opaque-a")
        self.assertFalse(p._last_recent["cam-a"])
        self.refresh_at(1005, 1010)
        self.assertEqual(attempts, [(1000, "ON", True), (1005, "ON", True)])
        self.assertTrue(p._last_recent["cam-a"])
        self.assert_observations(((1000, "opaque-a"),))

    def test_recent_off_retries_while_disconnected_and_recovers_on_reconnect(self):
        p = self.processor
        self.observe(1000, "opaque-a")
        attempts = self.fail_recent_at(1005)
        p.client.is_connected.return_value = False
        self.refresh_at(1005)
        self.assertTrue(p._last_recent["cam-a"])
        self.refresh_at(1010, 1015)
        self.assertFalse(p._last_recent["cam-a"])
        p.client.is_connected.return_value = True
        self.refresh_at(1020, 1025)
        self.assertEqual(attempts, [(1005, "OFF", True), (1010, "OFF", True),
                                    (1020, "ON", True)])
        self.assert_observations(((1000, "opaque-a"),))

    def test_publishers_and_cameras_are_isolated_within_each_cycle(self):
        p = self.processor
        p.present = {"cam-a": {}, "cam-b": {}}
        p._publish_health_heartbeat = Mock(side_effect=ValueError("synthetic-detail"))
        p._publish_presence = Mock(side_effect=[ValueError("synthetic-detail"), None] * 2)
        p._publish_label_mapping = Mock(side_effect=ValueError("synthetic-detail"))
        p.events["synthetic-id"] = dict(ended(), best_person="matched")
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles(2)
        self.assert_private(logs)
        self.assertEqual(p._publish_health_heartbeat.call_count, 2)
        self.assertEqual([c.args[0] for c in p._publish_presence.call_args_list],
                         ["cam-a", "cam-b"] * 2)
        self.assertEqual(p._publish_label_mapping.call_count, 2)
        self.assertFalse(p.events)

    def test_cycle_failure_recovers_and_bad_mapping_does_not_block_history(self):
        p = self.processor
        self.listener.time.time.side_effect = [RuntimeError("synthetic-detail"), 1000, 1000]
        self.gallery.persons.return_value = {"synthetic-id": {}}
        p.events["synthetic-id"] = ended()
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles(2)
        self.assert_private(logs)
        self.assertFalse(p.events)
        p.history.add.assert_called_once()
        p.ha_publisher.publish.assert_called_once()
        self.assertIsNone(p._last_label_mapping)

    def test_damaged_and_failed_events_do_not_block_siblings_or_rewrite_crop(self):
        p = self.processor
        damaged = {"ended": True}
        failed = ended()
        p.events = {"synthetic-id-0": damaged, "synthetic-id-1": failed,
                    "synthetic-id-2": ended("cam-b")}
        self.gallery.unknown_clusters.side_effect = [OSError("synthetic-detail"), None, None]
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles()
            self.assertEqual(list(p.events), ["synthetic-id-0", "synthetic-id-1"])
            self.assertIs(p.events["synthetic-id-0"], damaged)
            self.assertIs(p.events["synthetic-id-1"], failed)
            self.assertEqual([e["camera"] for e in p.recent], ["cam-b"])
            damaged.update(ended("cam-c"))
            self.gallery.unknown_clusters.side_effect = None
            self.cycles()
        self.assert_private(logs)
        self.assertFalse(p.events)
        self.assertEqual([c.args[2]["observation_key"]
                          for c in self.gallery.save_unknown.call_args_list],
                         ["synthetic-id-1:unknown", "synthetic-id-2:unknown",
                          "synthetic-id-0:unknown"])
        self.assertEqual(p.history.add.call_count, 3)
        self.assertEqual(p.ha_publisher.publish.call_count, 3)

    def test_lookup_retry_reuses_guarded_upgrade_and_completed_clustering(self):
        p = self.processor
        state = p.events["synthetic-id"] = ended()
        state["best_unknown"].update(from_clip=False, crop=SimpleNamespace(shape=(1, 2)))
        face = SimpleNamespace(bbox=(0, 0, 3, 1), normed_embedding=object())
        self.listener.upgrade_face = Mock(return_value=(face, object()))
        self.listener.crop_face = Mock(return_value=object())
        self.gallery.anonymous_person_uuid.side_effect = [OSError("synthetic-detail"), "opaque"]
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles()
            self.assertIs(p.events["synthetic-id"], state)
            p.ha_publisher.publish.assert_not_called()
            self.cycles()
        self.assert_private(logs)
        self.assertFalse(p.events)
        self.listener.upgrade_face.assert_called_once()
        self.assertIs(self.listener.upgrade_face.call_args.kwargs["storage_guard"],
                      self.gallery.storage_guard)
        self.gallery.unknown_clusters.assert_called_once()
        self.gallery.save_unknown.assert_called_once()
        self.assertIsNone(self.gallery.save_unknown.call_args.kwargs["full_bgr"])
        for sink in (self.gallery.save_unknown, p.history.add):
            self.assertIs(sink.call_args.args[0], self.listener.crop_face.return_value)
            self.assertIs(sink.call_args.args[1], face.normed_embedding)
        p.ha_publisher.publish.assert_called_once()

    def test_lost_write_acknowledgements_replay_the_same_observation_key(self):
        # Both existing stores support returning the row for a repeated key.
        def sink():
            rows = {}

            def write(crop, emb, meta, **kwargs):
                key = meta["observation_key"]
                if key not in rows:
                    rows[key] = dict(meta)
                    raise OSError("synthetic-detail")
                return "stored"

            return rows, write

        p = self.processor
        gallery, self.gallery.save_unknown.side_effect = sink()
        history, p.history.add.side_effect = sink()
        state = p.events["synthetic-id"] = ended()
        del state["start_time"]
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles()
            self.assertIs(p.events["synthetic-id"], state)
            self.gallery.unknown_clusters.assert_not_called()
            p.ha_publisher.publish.assert_not_called()
            self.cycles()
            self.assertIs(p.events["synthetic-id"], state)
            self.listener.time.time.return_value = 1005
            self.cycles()
        self.assert_private(logs)
        self.assertFalse(p.events)
        self.assertEqual(list(gallery), ["synthetic-id:unknown"])
        self.assertEqual(list(history), list(gallery))
        self.assertEqual(self.gallery.save_unknown.call_count, 2)
        self.gallery.unknown_clusters.assert_called_once()
        self.assertEqual(p.history.add.call_count, 2)
        self.assertEqual(p.history.add.call_args.args[2], history["synthetic-id:unknown"])
        self.assertEqual(p.last_seen_by_person["opaque-stored"]["last_seen"], 1000)
        p.ha_publisher.publish.assert_called_once()
        self.assertEqual(len(p.recent), 1)

    def test_failed_guarded_aggregate_rolls_back_and_retries_without_republishing(self):
        p = self.processor
        p.events["synthetic-id"] = ended()
        guard = p.storage_guard = object()
        mkdir = self.listener.mkdir_pinned = Mock()
        write = self.listener.atomic_write_text_pinned = Mock(
            side_effect=[OSError("synthetic-detail"), None])
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs(
                self.listener.log, logging.INFO) as logs:
            p.last_seen_path = Path(tmp) / "synthetic.json"
            self.cycles()
            self.assertIn("synthetic-id", p.events)
            self.assertFalse(p.last_seen_by_person)
            self.assertFalse(p.present)
            p.history.add.assert_not_called()
            self.cycles()
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assert_private(logs)
        self.assertEqual(mkdir.call_count, 2)
        self.assertEqual(write.call_count, 2)
        for call in mkdir.call_args_list + write.call_args_list:
            self.assertIs(call.args[-1], guard)
        self.assertFalse(p.events)
        self.assertEqual(p.last_seen_by_person["opaque-cam-a"]["last_seen"], 950)
        self.assertEqual(len(p.recent), 1)
        self.gallery.save_unknown.assert_called_once()
        self.gallery.unknown_clusters.assert_called_once()
        p.history.add.assert_called_once()
        self.assertTrue(p.history.add.call_args.args[2]["reported"])
        events = [json.loads(c.args[1]) for c in p.client.publish.call_args_list
                  if c.args[0] == "faceid/event"]
        self.assertEqual(events, [dict(anonymous_person_uuid="opaque-cam-a",
                                       camera="cam-a", last_seen=950)])
        p.ha_publisher.publish.assert_called_once_with(events[0])

    def test_partial_send_is_not_repeated_when_storage_retries_the_event(self):
        p = self.processor
        p.events["synthetic-id"] = ended()
        p.ha_publisher.publish_topic.side_effect = RuntimeError("synthetic-detail")
        p.ha_publisher.publish.side_effect = [RuntimeError("synthetic-detail"), None]
        p._save_last_seen = Mock(side_effect=[OSError("synthetic-detail"), None])
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles()
            self.assertIn("synthetic-id", p.events)
            self.cycles()
        self.assert_private(logs)
        self.assertFalse(p.events)
        sent = [c for c in p.client.publish.call_args_list if c.args[0] == "faceid/event"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(p.ha_publisher.publish.call_count, 2)
        self.assertEqual(p.ha_publisher.publish.call_args_list[0],
                         p.ha_publisher.publish.call_args_list[1])
        p.history.add.assert_called_once()
        self.assertTrue(p.history.add.call_args.args[2]["reported"])

    def test_recognition_retry_without_uid_does_not_remove_replacement(self):
        p = self.processor
        original = p.events["synthetic-id"] = ended()
        replacement = dict(ended(), ended=False)
        self.gallery.save_unknown.side_effect = None
        self.gallery.save_unknown.return_value = None

        def publish(eid, *args, **kwargs):
            if p._publish_recognition.call_count == 1:
                raise RuntimeError("synthetic-detail")
            p.events[eid] = replacement

        p._publish_recognition = Mock(side_effect=publish)
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles()
            self.assertIs(p.events["synthetic-id"], original)
            self.cycles()
        self.assert_private(logs)
        self.assertIs(p.events["synthetic-id"], replacement)
        self.gallery.save_unknown.assert_called_once()
        self.gallery.unknown_clusters.assert_not_called()
        self.assertIsNone(p._publish_recognition.call_args.kwargs["anonymous_person_uuid"])

    def test_guard_error_still_reaches_caller_and_restores_previous_state(self):
        p = self.processor
        p._record_observation("opaque", "cam-a", 940)
        p._save_last_seen = Mock(side_effect=RuntimeError("synthetic-detail"))
        with self.assertRaises(RuntimeError):
            p._record_observation("opaque", "cam-a", 960)
        self.assertEqual(p.last_seen_by_person, {
            "opaque": {"last_seen": 940, "cameras": {"cam-a": 940}},
        })

    def test_clip_queue_fault_retries_without_disturbing_waits_or_expiry(self):
        p = self.processor
        clip = dict(ended(), best_unknown=None)
        p.events = {
            "synthetic-id-clip": clip,
            "synthetic-id-active": dict(ended(), ended=False),
            "synthetic-id-recent": dict(ended(), last_try=999),
            "synthetic-id-expired": dict(ended(), ended=False, created=300, last_try=999),
            "synthetic-id-pending": dict(clip, clip_tried=True, clip_pending=True, clip_since=950),
            "synthetic-id-timeout": dict(clip, clip_tried=True, clip_pending=True, clip_since=600),
            "synthetic-id-full": dict(clip),
        }
        p.clip_queue = Mock()
        p.clip_queue.put_nowait.side_effect = [RuntimeError("synthetic-detail"), queue.Full, None]
        with self.assertLogs(self.listener.log, logging.INFO) as logs:
            self.cycles(2)
        self.assert_private(logs)
        self.assertEqual(set(p.events), {"synthetic-id-clip", "synthetic-id-active",
                                         "synthetic-id-recent", "synthetic-id-pending"})
        self.assertIs(p.events["synthetic-id-clip"], clip)
        self.assertTrue(clip["clip_pending"])
        self.assertEqual([c.args[0] for c in p.clip_queue.put_nowait.call_args_list],
                         ["synthetic-id-clip", "synthetic-id-full", "synthetic-id-clip"])
        self.gallery.save_unknown.assert_called_once()
        self.assertEqual(self.gallery.save_unknown.call_args.args[2]["event_id"],
                         "synthetic-id-expired")
