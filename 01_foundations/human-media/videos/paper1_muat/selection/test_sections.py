"""Check that a section edit never needs audio or timing from another section."""

import contextlib
import io
import json
import re
import tempfile
import unittest
import wave
from pathlib import Path

from narrate import HERE, RATE, SECTIONS, read_script, record, script_for, take_id


class SectionTests(unittest.TestCase):
    def test_independent_scripts_recover_the_full_cue_order(self) -> None:
        source = HERE / "SCRIPT.md"
        all_turns = read_script(source.read_text())
        turns = [
            cue
            for number in SECTIONS
            for cue in read_script(script_for(source, number), number)
        ]
        self.assertEqual(turns, all_turns)

    def test_source_anchors_are_unique_and_ordered(self) -> None:
        script = (HERE / "SCRIPT.md").read_text()
        turns = read_script(script)
        anchors = re.findall(r"(?m)^- `(\d{2}:[0-5]\d\.\d{3})` ", script)
        self.assertEqual(len(anchors), len(turns))
        self.assertEqual(anchors, sorted(set(anchors)))
        self.assertEqual(len(turns), 181)
        for cue in turns:
            self.assertNotRegex(cue["text"], r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself)\b")
        for section, last in [(5, "5.20"), (6, "6.22")]:
            ids = [t["id"] for t in turns if t["chapter"] == section]
            self.assertEqual(ids[-1], last)

    def test_intro_has_its_own_clock_and_only_needs_its_own_takes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "SCRIPT.md"
            source.write_text(
                script_for(HERE / "SCRIPT.md", 1)
                + "\n## 2. Unfinished\nNo script yet.\n"
            )
            out = root / "review"
            selected = read_script(script_for(source, 1), 1)
            for cue in selected:
                with wave.open(
                    str(root / (take_id(cue["text"]) + ".wav")), "wb"
                ) as wav:
                    wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    wav.writeframes(bytes(4000))
            with contextlib.redirect_stdout(io.StringIO()):
                record(root, out, source, 1)
            turns = json.loads((out / "turns.json").read_text())
            self.assertEqual(turns[0]["time"], "00:00.000")
            self.assertEqual([t["id"] for t in turns], [t["id"] for t in selected])
            self.assertEqual((out / "chapters.txt").read_text().count("[CHAPTER]"), 1)
            self.assertEqual(read_script((out / "SCRIPT.md").read_text(), 1), selected)

    def test_double_digit_section_uses_its_own_lines(self) -> None:
        source = HERE / "SCRIPT.md"
        for section in (10, 11, 12):
            selected = script_for(source, section)
            turns = read_script(selected, section)
            self.assertEqual(turns[0]["id"], f"{section}.01")
            self.assertEqual({t["chapter"] for t in turns}, {section})
            self.assertEqual(selected.count("## "), 1)

    def test_missing_section_aborts(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing section"):
            script_for(HERE / "SCRIPT.md", 99)


if __name__ == "__main__":
    unittest.main()
