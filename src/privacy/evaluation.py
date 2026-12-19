"""Residual-rate evaluation and paired prompt experiment helpers."""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .masking import mask_text
from .prompts import PROMPTS
from .residual_filter import check_residuals, regex_detections


def evaluate_residual_rate(detector: Any, data_path: str = "data/processed/test.jsonl") -> dict[str, Any]:
    """Run NER, regex masking, and gold-span comparison; report residual entities.

    This measures end-to-end masking coverage, not NER recall or regex quality.
    The gold data are used only locally and never sent to the configured LLM.
    """
    by_type: Counter[str] = Counter()
    masked_by_type: Counter[str] = Counter()
    documents = []
    total = masked = residual = 0
    with open(data_path, encoding="utf-8") as stream:
        examples = [json.loads(line) for line in stream if line.strip()]
    for example in examples:
        text = example["text"]
        detections = list(detector.detect(text))
        spans = {(item.get("start"), item.get("end"), item.get("text")) for item in detections}
        detections.extend(item for item in regex_detections(text)
                          if (item["start"], item["end"], item["text"]) not in spans)
        result = mask_text(text, detections)
        masked_spans = [(item["start"], item["end"]) for item in result.accepted]
        residual_entities = []
        for entity in example["entities"]:
            total += 1
            kind = entity["label"]
            by_type[kind] += 1
            # The metric is about disclosure: a wrong NER label still counts as
            # masked when the full gold value was replaced by any placeholder.
            if any(start <= entity["start"] and end >= entity["end"]
                   for start, end in masked_spans):
                masked += 1
                masked_by_type[kind] += 1
            else:
                residual += 1
                residual_entities.append({"type": kind, "start": entity["start"], "end": entity["end"]})
        documents.append({"id": example.get("id"), "annotated": len(example["entities"]),
                          "masked": len(example["entities"]) - len(residual_entities),
                          "residual": len(residual_entities), "residual_entities": residual_entities,
                          "regex_allowed": check_residuals(result.masked_text).allowed})
    categories = {kind: {"annotated": count, "masked": masked_by_type[kind],
                         "residual": count - masked_by_type[kind],
                         "residual_rate_percent": round(100 * (count - masked_by_type[kind]) / count, 2)}
                  for kind, count in sorted(by_type.items())}
    return {"documents": documents, "total_annotated": total, "masked": masked, "residual": residual,
            "residual_rate_percent": round(100 * residual / total, 2) if total else 0.0,
            "by_category": categories,
            "limitation": "Les entités manquées par le NER et non reconnues par les regex restent non masquées. Cette mesure n'est ni le rappel NER ni le taux de faux positifs; la regex médicale couvre uniquement le vocabulaire synthétique connu."}


def compare_prompts(samples: list[dict[str, str]], llm: Any,
                    out_csv: str | None = None) -> list[dict[str, Any]]:
    """Run A and B on identical masked samples and save an auditable rubric table.

    Automatic columns only measure placeholder preservation, answer presence,
    and recognizable reconstruction. Relevance and factuality require human review.
    """
    rows = []
    for index, sample in enumerate(samples):
        document, question = sample["document"], sample["question"]
        for name, system_prompt in PROMPTS.items():
            answer = llm.complete(system_prompt, document, question) if hasattr(llm, "complete") else llm(system_prompt, document, question)
            tokens = set(__import__("re").findall(r"\[[A-Z_]+_\d+\]", document))
            rows.append({"sample": sample.get("id", str(index)), "prompt": name,
                         "answer": answer, "answer_present": bool(answer and answer.strip()),
                         "preserved_tokens": sum(token in answer for token in tokens),
                         "tokens_in_document": len(tokens),
                         "possible_structured_residual": not check_residuals(answer).allowed,
                         "human_relevance_review": "à évaluer"})
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        fields = list(rows[0]) if rows else ["sample", "prompt", "answer"]
        with open(out_csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows
