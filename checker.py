"""Style spec, deterministic format checker, and shared prompts.

Single source of truth: distill.py filters generated data with check(),
evals.py scores model outputs with the same check().
"""

import json

STYLE_SPEC = (
    "You are a text-structuring engine. Given an arbitrary text passage, "
    "respond with ONLY a single JSON object, no markdown fences, no commentary. "
    'Schema: {"title": string of at most 8 words, "summary": string of at most '
    "2 sentences and at most 60 words, \"key_points\": array of 2 to 5 strings "
    "each at most 200 characters, \"entities\": array of 0 to 8 strings each at "
    "most 50 characters naming people, organizations, places or products "
    "mentioned}. Output must be valid parseable JSON and nothing else."
)

def check(text: str) -> tuple[bool, list[str]]:
    """Validate `text` against the JSON structured-summary spec.

    Returns (ok, reasons); reasons is empty iff ok is True.
    """
    s = text.strip()
    if s.startswith("```") or not (s.startswith("{") and s.endswith("}")):
        return False, ["fenced"]
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return False, ["not-json"]
    if not isinstance(obj, dict):
        return False, ["not-object"]

    reasons: list[str] = []
    expected = {"title", "summary", "key_points", "entities"}
    keys = set(obj)
    if keys != expected:
        missing = expected - keys
        extra = keys - expected
        if missing:
            reasons.append("missing-keys:" + ",".join(sorted(missing)))
        if extra:
            reasons.append("extra-keys:" + ",".join(sorted(extra)))
        return False, reasons

    title = obj["title"]
    if not isinstance(title, str) or not title:
        reasons.append("title-not-string")
    elif len(title) > 80:
        reasons.append("title-too-long")
    elif len(title.split()) > 8:
        reasons.append("title-too-many-words")

    summary = obj["summary"]
    if not isinstance(summary, str) or not summary:
        reasons.append("summary-not-string")
    elif len(summary.split()) > 60:
        reasons.append("summary-too-many-words")

    key_points = obj["key_points"]
    if not isinstance(key_points, list) or not all(
        isinstance(k, str) and k for k in key_points
    ):
        reasons.append("key-points-not-string-list")
    elif not 2 <= len(key_points) <= 5:
        reasons.append("key-points-count")
    elif any(len(k) > 200 for k in key_points):
        reasons.append("key-point-too-long")

    entities = obj["entities"]
    if not isinstance(entities, list) or not all(isinstance(e, str) for e in entities):
        reasons.append("entities-not-string-list")
    elif len(entities) > 8:
        reasons.append("entities-count")
    elif any(len(e) > 50 for e in entities):
        reasons.append("entity-too-long")

    return not reasons, reasons


if __name__ == "__main__":
    valid = (
        '{"title":"Two Systems","summary":"Two opposing groups argue.",'
        '"key_points":["Group A wants reform.","Group B opposes it."],'
        '"entities":["Group A","Group B"]}'
    )
    ok, why = check(valid)
    assert ok, why
    assert check("Sure! Here is a summary.")[0] is False
    ok, why = check("```json\n{}\n```")
    assert not ok and why == ["fenced"], why
    long_summary = (
        '{"title":"T","summary":"' + " ".join(["word"] * 61) +
        '","key_points":["a","b"],"entities":[]}'
    )
    ok, why = check(long_summary)
    assert not ok and why == ["summary-too-many-words"], why
    print("checker self-test OK")
