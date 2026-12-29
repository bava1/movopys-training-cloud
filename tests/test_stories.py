import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from src.evaluation.stories import collect, read, report


class StoryTests(unittest.TestCase):
    def test_interruption_resume_and_blind_report(self):
        scenarios = [f"scenario {i}" for i in range(10)]
        calls = []

        @contextmanager
        def model(version):
            def generate(prompt):
                calls.append((version, prompt))
                if len(calls) == 12:
                    raise RuntimeError("session ended")
                return dict(text="Тихий вечір.", at_limit=False)
            yield generate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "session ended"):
                collect(root, {}, scenarios, model)
            self.assertEqual(len(list((root / "stories").glob("*/*.json"))), 11)
            rows = collect(root, {}, scenarios, model)
            self.assertEqual((len(rows), len(calls)), (40, 41))
            report(root, scenarios, rows)
            report(root, scenarios, collect(root, {}, scenarios, model))
            self.assertEqual(len(calls), 41)
            page = (root / "reports/blind.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("<article>"), 40)
            self.assertNotIn("V0", page)
            for order in read(root / "reports/reveal.json").values():
                self.assertEqual(set(order), {"V0", "V1", "V2", "V3"})
