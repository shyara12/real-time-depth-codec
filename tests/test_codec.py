import json
import unittest
from pathlib import Path

from depthcodec import decode, encode


DESK = Path(__file__).resolve().parents[1] / "data" / "desk.jsonl"


class CodecTest(unittest.TestCase):
    def setUp(self):
        self.first, self.second, self.third = map(json.loads, DESK.read_text().splitlines())

    def test_stale_depth_is_cleared_before_object_disappears(self):
        previous = None
        for expected in (self.first, self.second, self.third):
            packet = json.loads(json.dumps(encode(expected, previous)))
            previous = decode(packet, previous)
            self.assertEqual(previous, expected)
            if expected is self.second:
                self.assertEqual(set(packet["put"]), {"mug", "mute"})
                self.assertEqual(previous["nodes"]["mug"]["depth"], {"kind": "unknown"})
                self.assertTrue(previous["nodes"]["mute"]["states"]["pressed"])
        self.assertNotIn("mug", previous["nodes"])
        self.assertIn("mug-in-photo", previous["nodes"])

    def test_lost_delta_requires_resync(self):
        delta = encode(self.third, self.second)
        with self.assertRaisesRegex(ValueError, "base"):
            decode(delta, self.first)
        self.assertEqual(decode(encode(self.third, keyframe=True), self.first), self.third)
        with self.assertRaisesRegex(ValueError, "stale"):
            decode(encode(self.second), self.third)

    def test_reject_wrong_clock_or_stream_even_with_matching_sequence(self):
        packet = encode(self.third, self.second)
        for change in ({"stream": "other"}, {"t_ms": 32}, {"seq": 1}, {"v": 2}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decode(packet | change, self.second)

    def test_reject_inconsistent_depth_or_spatial_frame(self):
        mug = self.first["nodes"]["mug"]
        for depth in ({"kind": "unknown", "value": 690}, {"kind": "measured_z_mm", "value": 0},
                      {"kind": "relative_near", "value": float("nan")}):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                encode(self.first | {"nodes": {"mug": mug | {"depth": depth}}})
        for key in ("photo", "mug-in-photo"):
            node = self.first["nodes"][key]
            node["depth"] = mug["depth"]
            with self.assertRaisesRegex(ValueError, "screen content"):
                encode(self.first)
            del node["depth"]

    def test_invalid_delta_cannot_leave_orphans_or_modify_base(self):
        packet = encode(self.second, self.first)
        with self.assertRaisesRegex(ValueError, "parent"):
            decode(packet | {"remove": ["photo"]}, self.first)
        self.assertIn("photo", self.first["nodes"])
        self.assertEqual(self.first["nodes"]["mug"]["depth"]["value"], 690)

    def test_reject_malformed_hierarchy_and_bounds(self):
        monitor = self.first["nodes"]["monitor"]
        for update in ({"parent": "monitor"}, {"parent": "photo"}, {"bounds": [0, 0, 0, 1]}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                nodes = self.first["nodes"] | {"monitor": monitor | update}
                encode(self.first | {"nodes": nodes})
