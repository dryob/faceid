"""Exercise retained label cleanup with the finalizer's in-memory fakes."""
from copy import deepcopy
import unittest
from unittest.mock import call

if __package__:
    from . import test_mqtt_finalizer
else:
    import test_mqtt_finalizer


KEEP = "00000000-0000-4000-8000-000000000001"
DROP = "00000000-0000-4000-8000-000000000002"
AGGREGATE = "faceid/label_mapping/state"
STATE = "faceid/label_mapping/" + DROP.replace("-", "_")
DISCOVERY = "homeassistant/sensor/faceid_label_" + DROP.replace("-", "_") + "/config"


class LabelExpiryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_mqtt_finalizer.FinalizerTests()
        self.fixture.setUp()
        self.processor = self.fixture.processor
        self.persons = self.fixture.gallery.persons
        self.persons.return_value = {
            "a": {"name": "Synthetic-A", "person_uuid": KEEP},
            "b": {"name": "Synthetic-B", "person_uuid": DROP},
        }
        self.processor.last_seen_by_person = {
            KEEP: {"last_seen": 900}, DROP: {"last_seen": 950},
        }
        self.retained = {}
        self.fail_topic = None
        self.publish = self.processor.ha_publisher.publish_topic
        self.publish.side_effect = self.receive
        self.fixture.cycles()
        self.publish.reset_mock()

    def receive(self, topic, payload, *, retain=False):
        if topic == self.fail_topic:
            return False
        if retain:
            if payload == "":
                self.retained.pop(topic, None)
            else:
                self.retained[topic] = deepcopy(payload)
        return True

    def test_removal_only_expires_the_two_retained_topics_once(self):
        self.assertEqual(self.retained[AGGREGATE]["count"], 2)
        self.assertIn(STATE, self.retained)
        self.assertIn(DISCOVERY, self.retained)
        expected = deepcopy(self.retained)
        del expected[STATE], expected[DISCOVERY]
        expected[AGGREGATE] = {"count": 1, "people": expected[AGGREGATE]["people"][:1]}
        history = deepcopy(self.processor.last_seen_by_person)

        del self.persons.return_value["b"]
        self.fixture.cycles()
        self.assertEqual(self.retained, expected)
        self.assertEqual(self.processor.last_seen_by_person, history)
        blanks = [c for c in self.publish.call_args_list if c.args[1] == ""]
        self.assertCountEqual(blanks, [call(STATE, "", retain=True),
                                       call(DISCOVERY, "", retain=True)])
        self.publish.reset_mock()
        self.fixture.cycles()
        self.publish.assert_not_called()

    def test_restart_does_not_infer_previous_labels_from_history(self):
        del self.persons.return_value["b"]
        restarted = self.fixture.listener.EventProcessor(
            {"faceid": {}}, None, self.fixture.gallery, None)
        restarted.last_seen_by_person = deepcopy(self.processor.last_seen_by_person)
        restarted.ha_publisher = self.processor.ha_publisher
        self.assertTrue(restarted._publish_label_mapping())
        self.assertEqual(self.retained[AGGREGATE]["count"], 1)
        self.assertIn(STATE, self.retained)
        self.assertIn(DISCOVERY, self.retained)
        self.assertFalse(any(c.args[1] == "" for c in self.publish.call_args_list))

    def test_failed_or_incomplete_reads_preserve_the_last_confirmed_mapping(self):
        class Interrupted(dict):
            def values(self):
                yield self["a"]
                raise OSError("synthetic-detail")

        class Truncated(dict):
            def values(self):
                yield self["a"]

        people = self.persons.return_value
        before = deepcopy(self.retained)
        confirmed = deepcopy(self.processor._last_label_mapping)
        bad_rows = [None, {}, {"name": "Synthetic-B"}, {"person_uuid": DROP},
                    {"name": " ", "person_uuid": DROP}]
        bad_rows.extend({"name": "Synthetic-B", "person_uuid": value}
                        for value in (None, " ", 123, KEEP, "invalid/topic", DROP[:-1]))
        reads = [AttributeError(), TypeError(), OSError("synthetic-detail"),
                 None, [], Interrupted(people), Truncated(people)]
        reads.extend({"a": people["a"], "b": row} for row in bad_rows)
        for read in reads:
            with self.subTest(read=read):
                self.persons.side_effect = [read]
                with self.assertLogs(self.fixture.listener.log) as logs:
                    self.assertFalse(self.processor._publish_label_mapping())
                self.fixture.assert_private(logs)
                self.publish.assert_not_called()
                self.assertEqual(self.retained, before)
                self.assertEqual(self.processor._last_label_mapping, confirmed)

        # A real empty snapshot can still expire both confirmed labels.
        self.persons.side_effect = None
        self.persons.return_value = {}
        self.fixture.cycles()
        self.assertEqual(self.retained[AGGREGATE], {"count": 0, "people": []})
        self.assertEqual(set(self.retained), {AGGREGATE, "faceid/health",
                                              "homeassistant/sensor/faceid_label_mapping/config"})

    def test_partial_publications_retry_until_both_topics_are_cleared(self):
        confirmed = deepcopy(self.processor._last_label_mapping)
        del self.persons.return_value["b"]
        for topic in (AGGREGATE, STATE, DISCOVERY):
            self.fail_topic = topic
            self.assertFalse(self.processor._publish_label_mapping())
            self.assertEqual(self.processor._last_label_mapping, confirmed)
            self.assertIn(topic, self.retained)
        self.fail_topic = None
        self.assertTrue(self.processor._publish_label_mapping())
        self.assertNotIn(STATE, self.retained)
        self.assertNotIn(DISCOVERY, self.retained)
        self.publish.reset_mock()
        self.fixture.cycles()
        self.publish.assert_not_called()

    def test_reverted_partial_addition_clears_discovery_without_touching_sibling(self):
        row = self.persons.return_value.pop("b")
        self.assertTrue(self.processor._publish_label_mapping())
        expected = deepcopy(self.retained)
        self.persons.return_value["b"] = row
        self.fail_topic = STATE
        self.assertFalse(self.processor._publish_label_mapping())
        self.assertIn(DISCOVERY, self.retained)
        self.assertNotIn(STATE, self.retained)
        del self.persons.return_value["b"]
        self.fail_topic = None
        self.fixture.cycles()
        self.assertEqual(self.retained, expected)
        self.publish.reset_mock()
        self.fixture.cycles()
        self.publish.assert_not_called()

    def test_reappearing_label_repairs_a_partial_removal(self):
        before = deepcopy(self.retained)
        removed = self.persons.return_value.pop("b")
        self.fail_topic = DISCOVERY
        self.assertFalse(self.processor._publish_label_mapping())
        self.persons.return_value["b"] = removed
        self.fail_topic = None
        self.fixture.cycles()
        self.assertEqual(self.retained, before)

    def test_overlapping_refresh_cannot_clear_the_surviving_label(self):
        people = self.persons.return_value
        del people["b"]

        def overlap(topic, payload, *, retain):
            if topic == STATE:
                # Another refresh sees an empty gallery midway through deletion.
                self.publish.side_effect = self.receive
                self.persons.return_value = {}
                self.processor._publish_label_mapping()
                self.persons.return_value = people
            return self.receive(topic, payload, retain=retain)

        self.publish.side_effect = overlap
        self.fixture.cycles(2)
        self.assertEqual(self.retained[AGGREGATE]["count"], 1)
        self.assertEqual(self.retained[AGGREGATE]["people"], self.processor._last_label_mapping)
        self.assertIn("faceid/label_mapping/" + KEEP.replace("-", "_"), self.retained)
