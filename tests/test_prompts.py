"""Prompt rendering tests.

The prompt renderer must substitute ``{name}`` placeholders without treating
literal JSON braces as format fields. The classifier stage in particular needs
its JSON schema to survive rendering.
"""

import unittest

from optimizer_agent.prompts import DEFAULT_PROMPT_CONFIG, create_prompt


class PromptBraceTests(unittest.TestCase):
    def test_classify_prompt_keeps_json_schema(self):
        data = {
            "task_description": "d",
            "mode_instruction": "m",
            "taxonomy_text": "t",
            "artifact": "a",
        }
        messages = create_prompt("core", data, DEFAULT_PROMPT_CONFIG["classify"])
        text = "\n".join(message["content"] for message in messages)
        self.assertIn("## Output", text)
        self.assertIn('"class"', text)

    def test_literal_braces_survive_rendering(self):
        flat = {
            "system": {"order": [], "prompts": {}},
            "user": {
                "order": ["output"],
                "prompts": {
                    "output": 'Return JSON: {"ok": true}. Code: {current_implementation}'
                },
            },
        }
        messages = create_prompt("core", {"current_implementation": "X"}, flat)
        self.assertEqual(
            messages[-1]["content"],
            'Return JSON: {"ok": true}. Code: X',
        )

    def test_nested_json_braces_survive_rendering(self):
        flat = {
            "system": {"order": [], "prompts": {}},
            "user": {
                "order": ["output"],
                "prompts": {
                    "output": '{"a": {"b": 1}, "code": {current_implementation}}'
                },
            },
        }
        messages = create_prompt("core", {"current_implementation": "X"}, flat)
        self.assertEqual(
            messages[-1]["content"],
            '{"a": {"b": 1}, "code": X}',
        )

    def test_missing_placeholder_drops_slot(self):
        flat = {
            "system": {"order": [], "prompts": {}},
            "user": {
                "order": ["a", "b"],
                "prompts": {"a": "A", "b": "needs {missing}"},
            },
        }
        messages = create_prompt("core", {}, flat)
        self.assertEqual(messages[-1]["content"], "A")


if __name__ == "__main__":
    unittest.main()
