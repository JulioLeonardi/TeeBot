"""
Plain-language coaching text for one swing, written by Claude Haiku 5.5 from the app result
(HANDOFF §9.3). The model sees only the pipeline's own numbers, cues and caveats as JSON, never
the video. It explains; it does not judge.

`coaching_text` returns None whenever the text can't be trusted or the call fails, and the page
then shows the pipeline's cue text as before:
- the API call fails, is refused, or stops early;
- the text contains a number that isn't in the input (rounding, percent and ms-to-seconds forms
  of input numbers are allowed).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

MODEL = "claude-haiku-5-5"
UNCERTAIN_BELOW = 0.3   # the page marks metrics below this reliability as "(low)"
SMALL_INTS = set(range(11))   # counting words written as digits ("2 swings") are fine

# Signed metrics go to the model as a finished sentence with the direction in words. Haiku misread
# the signs otherwise: in the first trial a negative head rise (the head dropped) became "rose" in
# 5 of 11 texts, and an amount plus a direction field didn't fix it (the description said "rise").
# (sentence, positive word, negative word); signs follow METRICS in src/analysis/metrics.py.
FINDINGS = {
    "head_vertical_impact_bh": ("From address to impact the head moved {d} by {a} body heights.", "up", "down"),
    "pelvis_toward_ball_impact_bh": ("From address to impact the pelvis moved {a} body heights {d}.",
                                     "toward the ball", "away from the ball"),
    "head_toward_ball_impact_bh": ("From address to impact the head moved {a} body heights {d}.",
                                   "toward the ball", "away from the ball"),
    "torso_forward_bend_change_impact_deg": ("From address to impact the torso became {a} degrees {d}.",
                                             "more bent over", "more upright"),
    "hands_above_shaft_plane_top_bh": ("At the top the hands were {a} body heights {d} the address shaft line.",
                                       "above", "below"),
    "p6_shaft_steepness_vs_address_deg": ("When the hands reached hip height in the downswing, the shaft was {a} degrees {d} than at address.",
                                          "steeper", "shallower"),
    "shaft_steepness_change_impact_deg": ("At impact the shaft was {a} degrees {d} than at address.", "steeper", "shallower"),
    "head_toward_target_impact_bh": ("From address to impact the head moved {a} body heights {d}.",
                                     "toward the target", "away from the target"),
    "pelvis_toward_target_impact_bh": ("From address to impact the pelvis moved {a} body heights {d}.",
                                       "toward the target", "away from the target"),
    "forward_shaft_lean_impact_deg": ("At impact the shaft leaned {a} degrees from vertical, with the grip {d} the clubhead.",
                                      "ahead of", "behind"),
    "spine_tilt_address_deg": ("At address the torso tilted {a} degrees from vertical, {d}.",
                               "away from the target", "toward the target"),
    "finish_pelvis_over_lead_foot_bh": ("In the finish the pelvis was {a} body heights {d} the lead ankle.",
                                        "past", "behind"),
}

SYSTEM = """You write a short summary of a golf swing analysis for the golfer who filmed it.
The input is JSON measured by a computer-vision pipeline from one phone video.

Rules:
- Coaching points come only from "cues". Explain each cue in plain words, with its severity.
- Some measurements come as a "finding" sentence. Keep its direction words (up, down, toward, away, steeper and so on) exactly as written.
- If "cues" is empty, say that no issues were flagged, then describe in plain words what a few of the measurements show.
- Do not call any measurement or the swing good, bad, steady, normal or a fault, do not praise, and do not compare with typical or professional values. Do not suggest drills.
- Do not guess why a measurement is unreliable or why anything happened.
- Mention at most four measurements, preferring the most reliable.
- Use only numbers that appear in the input. You may round them. Do not compute new ones.
- A measurement marked "uncertain": true may be mentioned only as uncertain. Do not call any other measurement uncertain, rough or less reliable, and do not comment on how reliable it is.
- Pass on the caveat of any measurement you mention, as the general condition it states (for example "short or cut-off finishes give few frames"). Do not claim the caveat applies to this swing, and do not draw a conclusion from it (not "so this figure rests on few frames").
- End with one sentence saying that some things, such as hip and shoulder turn, can't be measured from one camera.
- Units: "bh" is the golfer's body height (0.05 bh is 5% of body height); "deg" is degrees; "ms" is milliseconds.
- Write 80 to 150 words of plain text in the second person, in one or two paragraphs. No markdown, headings or lists."""


def prompt_input(swing: Dict[str, Any]) -> Dict[str, Any]:
    """The part of an app-result swing the model sees."""
    return {
        "view": swing.get("view"),
        "cues": [{k: c.get(k) for k in ("cue", "severity", "confidence", "phase", "evidence_summary")}
                 for c in swing.get("cues") or []],
        "metrics": [_metric(m) for m in swing.get("metrics") or [] if m.get("value") is not None],
        "not_measured": sorted((swing.get("not_measured") or {}).keys()),
        "notes": swing.get("notes") or [],
    }


def _metric(m: Dict[str, Any]) -> Dict[str, Any]:
    v = float(m["value"])
    # The flag, not the reliability number: Haiku applied the 0.3 bar itself and got it wrong
    # (called a 0.34 reading uncertain).
    out = {"name": m["name"], "caveat": m.get("caveat")}
    if float(m["reliability"]) < UNCERTAIN_BELOW:
        out["uncertain"] = True
    if m["name"] in FINDINGS:
        sentence, pos, neg = FINDINGS[m["name"]]
        a = f"{abs(v):.3g}"
        out["amount"] = float(a)              # the number check compares against what the sentence shows
        out["finding"] = sentence.format(a=a, d=pos if v >= 0 else neg)
    else:
        out.update(value=round(v, 3), unit=m.get("unit"), description=m.get("description"))
    return out


def coaching_text(swing: Dict[str, Any], client: Any) -> Optional[Dict[str, Any]]:
    """{"text", "model"} for one swing, or None (see module docstring). `client` is an
    anthropic.Anthropic (or anything with the same messages.create)."""
    import anthropic

    data = prompt_input(swing)
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=2048,                  # thinking counts towards it (up to ~1,000 in the trial); the text ~300
            output_config={"effort": "low"},
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(data)}],
        )
    except anthropic.APIError as e:
        log.warning("coaching text: API error %s", e)
        return None
    if resp.stop_reason != "end_turn":
        log.warning("coaching text: stop_reason %s (%s)", resp.stop_reason, getattr(resp, "stop_details", None))
        return None
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if not text:
        return None
    extra = unsupported_numbers(text, data)
    if extra:
        log.warning("coaching text: numbers not in the input %s: %s", extra, text)
        return None
    log.info("coaching text: %s in / %s out tokens", resp.usage.input_tokens, resp.usage.output_tokens)
    return {"text": text, "model": MODEL}


def unsupported_numbers(text: str, data: Dict[str, Any]) -> list:
    """Numbers in `text` that aren't an input number at the precision written."""
    values = []
    for m in data["metrics"]:
        v = abs(m["amount"] if "amount" in m else m["value"])
        values.append(v)
        if m["name"].endswith("_bh") or m.get("unit") == "bh":
            values.append(v * 100)            # as a percent of body height
        if m.get("unit") == "ms":
            values.append(v / 1000)           # as seconds
    for c in data["cues"]:
        if isinstance(c.get("confidence"), (int, float)):
            values += [abs(c["confidence"]), abs(c["confidence"]) * 100]
        for tok in re.findall(r"\d+(?:\.\d+)?", c.get("evidence_summary") or ""):   # e.g. "pose visibility=0.500"
            values += [float(tok), float(tok) * 100]
    bad = []
    for tok in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text):   # "5,367" is one number
        tok = tok.replace(",", "")
        y = float(tok)
        d = len(tok.split(".")[1]) if "." in tok else 0
        if d == 0 and y in SMALL_INTS:
            continue
        if not any(round(v, d) == y for v in values):
            bad.append(tok)
    return bad
