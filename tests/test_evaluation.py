import json

from src.privacy.evaluation import evaluate_residual_rate


class WrongLabelDetector:
    def detect(self, text):
        value = "demo@example.com"
        start = text.index(value)
        return [{"text": value, "type": "NOM", "start": start,
                 "end": start + len(value), "score": .8}]


def test_residual_rate_counts_masking_even_if_ner_label_is_wrong(tmp_path):
    text = "Contact demo@example.com"
    dataset = tmp_path / "test.jsonl"
    dataset.write_text(json.dumps({"id": "x", "text": text, "entities": [{
        "start": text.index("demo@example.com"), "end": len(text),
        "label": "EMAIL", "text": "demo@example.com"}]}) + "\n", encoding="utf-8")
    result = evaluate_residual_rate(WrongLabelDetector(), str(dataset))
    assert result["masked"] == 1
    assert result["residual"] == 0
    assert result["residual_rate_percent"] == 0
