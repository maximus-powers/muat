"""Regression tests for the short edit and its sample boundaries."""

import json
import unittest
from pathlib import Path

import short


class EditTests(unittest.TestCase):
    def setUp(self):
        self.edit = json.loads(Path(__file__).with_name("short.json").read_text())
        self.ids = [i for _, clips in self.edit for clip in clips for i in clip["ids"]]
        self.source = {}
        for n, key in enumerate(self.ids):
            base = 24000 * n
            self.source[key] = {
                "id": key,
                "chapter": int(key.split(".")[0]),
                "title": "Source",
                "text": "One sentence.",
                "start": base,
                "speech": base + 1000,
                "stop": base + 9000,
                "end": base + 12000,
                "kind": "original",
            }

    def test_edit(self):
        self.assertEqual([len(c) for _, c in self.edit], [4, 2, 3, 2, 4, 4])
        self.assertEqual(len(set(self.ids)), 64)
        self.assertEqual(
            self.ids, sorted(self.ids, key=lambda x: tuple(map(int, x.split("."))))
        )
        self.assertEqual(self.ids[-3:], ["12.01", "12.02", "12.04"])
        self.assertEqual(self.ids[43:47], ["5.11", "5.12", "5.13", "5.14"])

    def test_exact_splice(self):
        pcm = b"".join(bytes([i]) * 24000 + bytes([255]) * 24000 for i in range(64))
        clips, track = short.splice(self.edit, self.source, pcm)
        self.assertEqual(track, b"".join(bytes([i]) * 24000 for i in range(64)))
        self.assertEqual(clips[-1]["end"], 64 * 12000)
        self.assertEqual(clips[-1]["section"], 6)
        self.assertEqual(clips[-1]["cues"][0]["chapter"], 12)
        for i, cue in enumerate(t for c in clips for t in c["cues"]):
            self.assertEqual(cue["id"], self.ids[i])
            self.assertEqual(
                [cue[k] for k in short.TIMES],
                [i * 12000 + j for j in (0, 1000, 9000, 12000)],
            )

    def test_reject_wrong_order_or_duplicate(self):
        ids = self.edit[0][1][0]["ids"]
        for bad in (ids[0], "1.04", "99.99"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ids[1] = bad
                short.splice(self.edit, self.source, bytes(64 * 48000))

    def test_recording_contract(self):
        expected = {
            f"{c}.{n:02}"
            for c, a, b in ((1, 1, 7), (5, 11, 21), (6, 15, 23))
            for n in range(a, b)
        }
        report = {
            "mode": "complete",
            "rehearsal": False,
            "missing": {},
            "unchanged": 157,
            "zac": 24,
            "changes": dict.fromkeys(expected, "Recorded"),
        }
        short.check_mode(report, False)
        for bad in [
            {"unchanged": 160, "zac": 21},
            {"zac": 23},
            {"rehearsal": True},
            {"changes": {**report["changes"], "1.07": "Wrong cue"}},
            {"changes": dict.fromkeys(expected - {"1.03"} | {"1.08"}, "Wrong set")},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                short.check_mode({**report, **bad}, False)
        partial = dict(report, mode="interim", missing={"1.04": "Missing"}, zac=23)
        short.check_mode(partial, True)
        with self.assertRaises(ValueError):
            short.check_mode(partial, False)

    def test_no_missing_sound(self):
        with self.assertRaises(ValueError):
            short.splice(self.edit, self.source, b"")
        with self.assertRaisesRegex(ValueError, "complete"):
            short.check_mode(
                {
                    "mode": "interim",
                    "rehearsal": False,
                    "missing": {"1.01": "Missing"},
                    "changes": {},
                    "unchanged": 157,
                    "zac": 23,
                },
                False,
            )


if __name__ == "__main__":
    unittest.main()
