"""CPU controls for the stored-answer BFCL reader (requires bfcl-eval==2026.3.23)."""
import importlib.util
import json
from pathlib import Path
import unittest

if importlib.util.find_spec("bfcl_eval") is None:
    raise unittest.SkipTest("Install bfcl-eval==2026.3.23 to run the BFCL reader controls")

SOURCE = Path(__file__).resolve().parents[1] / "evaluate/general_skills/bfcl_reread.py"
SPEC = importlib.util.spec_from_file_location("bfcl_reread", SOURCE)
reader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reader)


def answer(text, mode="fc", calls=None, category="simple_python"):
    return {"raw_text": text, "mode": mode, "tool_calls": calls or [], "category": category}


class StoredAnswerReaderTests(unittest.TestCase):
    def test_json_argument_spellings_and_strings(self):
        for key in ("params", "parameters", "arguments"):
            for args in ({"x": 2}, '{"x": 2}'):
                with self.subTest(key=key, args=args):
                    text = json.dumps({"name": "f", key: args})
                    self.assertEqual(reader.decode(answer(text)), ([{"f": {"x": 2}}], "json"))

    def test_python_and_fenced_text_in_both_modes(self):
        for mode in ("prompt", "fc"):
            for text in ("f(x=2)", "```python\nf(x=2)\n```", "```\nf(x=2)\n```"):
                with self.subTest(mode=mode, text=text):
                    self.assertEqual(reader.decode(answer(text, mode)), ([{"f": {"x": 2}}], "py"))

    def test_structured_calls_win_over_conflicting_text(self):
        calls = [{"function": {"name": "f", "arguments": '{"x": 2}'}}]
        self.assertEqual(reader.decode(answer('g(x=7)', calls=calls)), ([{"f": {"x": 2}}], "fc"))

    def test_invalid_structured_arguments_do_not_fall_back(self):
        calls = [{"function": {"name": "f", "arguments": "{"}}]
        with self.assertRaises(ValueError):
            reader.decode(answer('f(x=2)', calls=calls))

    def test_json_lists_and_exclusive_call_blocks(self):
        call = '{"name":"f","params":{"x":2}}'
        expected = [{"f": {"x": 2}}, {"f": {"x": 2}}]
        for text in (f"[{call}, {call}]", f"<tool_call>{call}</tool_call>\n<tool_call>{call}</tool_call>"):
            self.assertEqual(reader.decode(answer(text)), (expected, "json"))

    def test_json_is_not_extracted_from_prose(self):
        call = '{"name":"f","params":{"x":2}}'
        for text in (f"Here is a call: {call}", f"Explanation <tool_call>{call}</tool_call>",
                     f"<tool_call>{call}</tool_call> trailing"):
            self.assertIsNone(reader.json_calls(text))

    def test_malformed_calls_are_rejected(self):
        for text in ('{"name":3}', '{"name":"f","params":[]}', '{"name":"f","arguments":"{"}',
                     '[{"name":"f"}, {"other":1}]', 'null', '{"function":{"name":"f"}}'):
            self.assertIsNone(reader.json_calls(text), text)
        self.assertEqual(reader.json_calls('{"name":"f"}'), [{"f": {}}])

    def test_no_call_credit_depends_on_recognised_calls(self):
        for text, right in [('No tool is needed.', True), ('[]', True), ('', True),
                            ('f(x=2)', False), ('{"name":"f","params":{"x":2}}', False)]:
            for mode in ("prompt", "fc"):
                a = answer(text, mode, category="irrelevance")
                calls, how = reader.decode(a)
                self.assertEqual(reader.grade(a, calls, how, None, None), right, (text, mode))

    def test_official_checker_still_rejects_wrong_function_and_arguments(self):
        entry = reader.load_dataset_entry("simple_python")[0]
        truths = {g["id"]: g for g in reader.load_ground_truth_entry("simple_python")}
        for text in ('{"name":"unknown_function","params":{}}',
                     json.dumps({"name": entry["function"][0]["name"], "params": {}})):
            a = answer(text)
            calls, how = reader.decode(a)
            self.assertFalse(reader.grade(a, calls, how, entry, truths[entry["id"]]))


if __name__ == "__main__":
    unittest.main()
