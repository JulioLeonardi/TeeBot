import json
import unittest
from types import SimpleNamespace as NS

import anthropic
import httpx2

from src.feedback.coaching_text import MODEL, coaching_text, prompt_input, unsupported_numbers

SWING = {
    "view": "down_the_line",
    "cues": [],
    "metrics": [
        {"name": "tempo_backswing_ms", "value": 3100.0, "unit": "ms", "reliability": 0.368,
         "description": "Takeaway to top.", "caveat": "Video time."},
        {"name": "tempo_ratio", "value": 3.72, "unit": "ratio", "reliability": 0.368,
         "description": "Backswing / downswing duration.", "caveat": "Depends on top and impact timing."},
        {"name": "head_vertical_impact_bh", "value": -0.0511, "unit": "bh", "reliability": 0.2,
         "description": "Head rise from address to impact (positive = up).", "caveat": "Image-vertical only."},
    ],
    "not_measured": {"hip_turn_deg": "needs depth"},
    "notes": [],
    "events": {"impact": {"frame_idx": 128}},
}


def _resp(text, stop="end_turn", thinking=False):
    content = ([NS(type="thinking", thinking="", signature="s")] if thinking else []) + [NS(type="text", text=text)]
    return NS(stop_reason=stop, stop_details=None, content=content, usage=NS(input_tokens=900, output_tokens=200))


class _Client:
    def __init__(self, result):
        self.result, self.calls = result, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class TestCoachingText(unittest.TestCase):
    def test_request_and_text(self):
        c = _Client(_resp("No issues were flagged. Your tempo ratio was about 3.7, backswing 3.1 seconds.", thinking=True))
        out = coaching_text(SWING, c)
        self.assertEqual(out["model"], MODEL)
        self.assertTrue(out["text"].startswith("No issues"))
        kw = c.calls[0]
        self.assertEqual(kw["model"], "claude-haiku-5-5")
        self.assertNotIn("temperature", kw)
        sent = json.loads(kw["messages"][0]["content"])
        self.assertNotIn("events", sent)                      # only cues, metrics and caveats
        self.assertEqual(sent["not_measured"], ["hip_turn_deg"])

    def test_signed_metrics_go_as_a_sentence(self):
        head = next(m for m in prompt_input(SWING)["metrics"] if m["name"] == "head_vertical_impact_bh")
        self.assertEqual(head["finding"], "From address to impact the head moved down by 0.0511 body heights.")
        self.assertNotIn("value", head)
        self.assertNotIn("description", head)          # "Head rise ..." made Haiku say "rose"
        tempo = next(m for m in prompt_input(SWING)["metrics"] if m["name"] == "tempo_ratio")
        self.assertEqual(tempo["value"], 3.72)
        self.assertTrue(head["uncertain"])                 # reliability 0.2
        self.assertNotIn("uncertain", tempo)              # 0.368
        self.assertNotIn("reliability", tempo)

    def test_invented_number_falls_back(self):
        c = _Client(_resp("Tour players average a ratio of 3.0; yours is 3.72."))
        self.assertIsNone(coaching_text(SWING, c))

    def test_refusal_and_early_stop_fall_back(self):
        self.assertIsNone(coaching_text(SWING, _Client(_resp("", stop="refusal"))))
        self.assertIsNone(coaching_text(SWING, _Client(_resp("Your tempo", stop="max_tokens"))))

    def test_api_error_falls_back(self):
        err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
        self.assertIsNone(coaching_text(SWING, _Client(err)))

    def test_number_forms_allowed(self):
        data = prompt_input(SWING)
        ok = "Ratio 3.72 (about 4), backswing 3100 ms or 3.1 s, head 5% of body height, 2 swings."
        self.assertEqual(unsupported_numbers(ok, data), [])
        self.assertEqual(unsupported_numbers("A ratio of 2.5 or 15 degrees.", data), ["2.5", "15"])
        self.assertEqual(unsupported_numbers("Backswing about 3,100 ms; ratios 3.72, 2.5.", data), ["2.5"])

    def test_cue_evidence_numbers_allowed(self):
        swing = dict(SWING, cues=[{"cue": "Possible issue: tracking quality is weak.", "severity": "med",
                                   "confidence": 0.6, "evidence_summary": "pose visibility=0.500"}])
        self.assertEqual(unsupported_numbers("Only 50% of points were visible (0.5), confidence 60%.", prompt_input(swing)), [])


if __name__ == "__main__":
    unittest.main()
