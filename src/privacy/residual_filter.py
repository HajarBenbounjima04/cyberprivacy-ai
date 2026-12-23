"""Configurable residual checks for structured identifiers.

Regex rules are a safety net for recognizable formats, not a guarantee for
free-text names, addresses, or medical information.
"""

from dataclasses import dataclass
import re
from typing import Pattern

from src.data.generate_dataset import MEDICAL as SYNTHETIC_MEDICAL_TERMS


@dataclass(frozen=True)
class Residual:
    type: str
    start: int
    end: int
    pattern: str
    message: str


@dataclass(frozen=True)
class ResidualCheck:
    allowed: bool
    residuals: tuple[Residual, ...]


# These patterns target common formats in the synthetic dataset and can be
# overridden by passing a custom mapping to check_residuals.
DEFAULT_PATTERNS: dict[str, str] = {
    "EMAIL": r"(?i)(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])(?!\.\w)",
    "TELEPHONE": r"(?<!\w)(?:\+212\s?(?:[5-7])(?:[ .-]?\d){8,9}|0[5-7](?:[ .-]?\d){8})(?!\w)",
    "IBAN": r"(?i)(?<![A-Z0-9])(?:MA|FR)(?:\s?\d){25,26}(?![A-Z0-9])",
    "CARTE_BANCAIRE": r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
    "CIN": r"(?i)(?<![A-Z0-9])[A-Z]{1,2}\d{5,6}(?![A-Z0-9])",
    "PASSEPORT": r"(?i)(?<![A-Z0-9])[A-Z]{2}\d{7}(?![A-Z0-9])",
    "CNSS": r"(?<!\d)\d{9}(?!\d)",
    "IP": r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d)(?!\.\d)",
    "PLAQUE": r"(?<!\w)\d{1,5}-[ABDEHJ]-\d{1,2}(?!\w)",
    # Conservative: any matching date is masked, not only birth dates.
    "DATE_NAISSANCE": r"(?i)(?<!\d)(?:(?:0?[1-9]|[12]\d|3[01])[/.-](?:0?[1-9]|1[0-2])[/.-](?:19|20)\d{2}|(?:19|20)\d{2}-\d{2}-\d{2})(?!\d)|(?<!\w)(?:0?[1-9]|[12]\d|3[01])\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+(?:19|20)\d{2}(?!\w)",
    # Covers only the closed vocabulary used by this synthetic dataset.
    "MEDICAL": r"(?i)(?<!\w)(?:" + "|".join(
        re.escape(term) for term in sorted(SYNTHETIC_MEDICAL_TERMS, key=len, reverse=True)
    ) + r")(?!\w)",
}


def regex_detections(text: str, patterns: dict[str, str | Pattern[str]] | None = None) -> list[dict[str, object]]:
    """Turn configured regex matches into detections usable by ``mask_text``."""
    compiled = patterns if patterns is not None else DEFAULT_PATTERNS
    detections: list[dict[str, object]] = []
    for kind, expression in compiled.items():
        regex = re.compile(expression) if isinstance(expression, str) else expression
        for match in regex.finditer(text):
            detections.append({"text": match.group(), "type": kind, "start": match.start(),
                               "end": match.end(), "score": 1.0})
    detections.sort(key=lambda item: (item["start"], item["end"]))
    return detections


def check_residuals(text: str, patterns: dict[str, str | Pattern[str]] | None = None) -> ResidualCheck:
    """Return findings without ever including matched personal values."""
    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne")
    compiled = patterns if patterns is not None else DEFAULT_PATTERNS
    found: list[Residual] = []
    for kind, expression in compiled.items():
        regex = re.compile(expression) if isinstance(expression, str) else expression
        for match in regex.finditer(text):
            found.append(Residual(kind, match.start(), match.end(), regex.pattern,
                                  f"Résidu détecté pour la catégorie {kind} (valeur masquée)."))
    found.sort(key=lambda item: (item.start, item.end, item.type))
    return ResidualCheck(not found, tuple(found))
