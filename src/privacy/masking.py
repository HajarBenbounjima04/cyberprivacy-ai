"""Span-based masking. The reversible map stays local to the caller."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MaskResult:
    masked_text: str
    # Local-only map. Never pass this object to an LLM or serialize it to logs.
    token_to_value: dict[str, str] = field(default_factory=dict, repr=False)
    accepted: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)


def mask_text(text: str, entities: list[dict[str, Any]]) -> MaskResult:
    """Replace valid NER character spans with stable, per-type numbered tokens.

    Repeated (type, value) pairs reuse a token. Invalid spans are skipped and
    reported without echoing their values. For overlaps, the longest valid span
    wins; ties favor the earlier start and input order.
    """
    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne")
    candidates, rejected = [], []
    for idx, ent in enumerate(entities or []):
        try:
            start, end = ent["start"], ent["end"]
            kind, value = ent["type"], ent["text"]
            if (not isinstance(start, int) or isinstance(start, bool) or
                    not isinstance(end, int) or isinstance(end, bool) or
                    not isinstance(kind, str) or not kind or not isinstance(value, str) or
                    start < 0 or end <= start or end > len(text) or text[start:end] != value):
                raise ValueError
            candidates.append((start, end, kind, value, idx))
        except (KeyError, TypeError, ValueError):
            rejected.append({"reason": "détection invalide", "index": str(idx)})

    # Prefer broad coverage when spans overlap; then restore source order.
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0], item[4]))
    chosen, occupied = [], []
    for item in candidates:
        start, end = item[:2]
        if any(start < other_end and end > other_start for other_start, other_end in occupied):
            rejected.append({"reason": "chevauchement ignoré", "index": str(item[4])})
            continue
        chosen.append(item)
        occupied.append((start, end))
    chosen.sort(key=lambda item: item[0])

    counts, value_to_token, token_to_value, output = {}, {}, {}, []
    cursor = 0
    accepted = []
    for start, end, kind, value, _ in chosen:
        output.append(text[cursor:start])
        key = (kind, value)
        token = value_to_token.get(key)
        if token is None:
            counts[kind] = counts.get(kind, 0) + 1
            token = f"[{kind}_{counts[kind]}]"
            value_to_token[key] = token
            token_to_value[token] = value
        output.append(token)
        accepted.append({"text": value, "type": kind, "start": start, "end": end, "token": token})
        cursor = end
    output.append(text[cursor:])
    return MaskResult("".join(output), token_to_value, accepted, rejected)
