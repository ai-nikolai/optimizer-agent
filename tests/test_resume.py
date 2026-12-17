"""Resume/extension tests for a completed optimizer-agent experiment."""

import json
import tempfile
import unittest
from pathlib import Path

from optimizer_agent.main import Agent
from tests.test_units import EVAL_SCRIPT, RecordingServer


class ResumeTests(unittest.TestCase):
    def test_completed_run_can_be_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            baseline = tmp / "baseline.py"
            evaluator = tmp / "evaluate.py"
            experiments = tmp / "experiments"
            baseline.write_text("BASELINE = 1")
            evaluator.write_text(EVAL_SCRIPT)

            first_server = RecordingServer(["```python\nA = 1\n```"])
            first_agent = Agent(
                num_iterations=1, num_samples=1, server=first_server
            )
            first = first_agent.run(
                baseline=str(baseline),
                evaluate=str(evaluator),
                experiments_dir=str(experiments),
            )
            self.assertEqual(len(first), 1)

            extra_server = RecordingServer(["```python\nB = 2\n```"])
            extra_agent = Agent(
                num_iterations=2, num_samples=1, server=extra_server
            )
            extended = extra_agent.run(
                baseline=str(baseline),
                evaluate=str(evaluator),
                experiments_dir=str(experiments),
            )
            self.assertEqual(len(extended), 2)
            self.assertEqual(len(extra_server.calls), 1)
            self.assertIn("A = 1", extra_server.calls[0][-1]["content"])
            summary = json.loads((experiments / "summary.json").read_text())
            self.assertEqual(len(summary["history"]), 2)

    def test_dynamic_map_elites_resume_restores_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            baseline = tmp / "baseline.py"
            evaluator = tmp / "evaluate.py"
            experiments = tmp / "experiments"
            baseline.write_text("BASELINE = 1")
            evaluator.write_text(EVAL_SCRIPT)

            first_server = RecordingServer(
                [
                    "```python\nA = 1\n```",
                    '{"class": "cell_a", "new": true, "description": "cell a"}',
                ]
            )
            first_agent = Agent(
                num_iterations=1,
                num_samples=1,
                num_map_elites=1,
                predecessor_selection_method="map_elites",
                map_elites_method="dynamic",
                server=first_server,
            )
            first = first_agent.run(
                baseline=str(baseline),
                evaluate=str(evaluator),
                experiments_dir=str(experiments),
            )
            self.assertEqual(len(first), 1)
            summary = json.loads((experiments / "summary.json").read_text())
            self.assertEqual(summary["history"][0]["other"], "cell_a")

            extra_server = RecordingServer(
                [
                    "```python\nB = 2\n```",
                    '{"class": "cell_a", "new": false, "description": "cell a"}',
                ]
            )
            extra_agent = Agent(
                num_iterations=2,
                num_samples=1,
                num_map_elites=1,
                predecessor_selection_method="map_elites",
                map_elites_method="dynamic",
                server=extra_server,
            )
            extended = extra_agent.run(
                baseline=str(baseline),
                evaluate=str(evaluator),
                experiments_dir=str(experiments),
            )
            self.assertEqual(len(extended), 2)
            # Only the new candidate's core + classifier calls; the old
            # candidate's cell was restored from history without reclassifying.
            self.assertEqual(len(extra_server.calls), 2)


if __name__ == "__main__":
    unittest.main()
