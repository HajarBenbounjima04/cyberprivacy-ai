import json, re, sys
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from src.common.labels import ID2LABEL

class Detector:
    """detect(text) -> [{"text","type","start","end","score"}] (offsets dans le texte complet).
    Les lignes longues sont découpées en fenêtres de 256 tokens avec chevauchement.
    Le score = probabilité moyenne des tokens (NON calibrée, ce n'est pas une certitude)."""
    def __init__(self, model_dir, max_length=256):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
        self.max_length = max_length

    @torch.no_grad()
    def _detect_line(self, line, offset):
        # Tokenizer overflow windows cover long lines instead of silently
        # dropping everything after max_length. Offset mappings remain relative
        # to the original line; overlap gives entities context at window edges.
        stride = min(32, max(0, self.max_length - 2))
        enc = self.tok(line, truncation=True, max_length=self.max_length, stride=stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True,
                       padding=True, return_tensors="pt")
        offsets_by_window = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping", None)
        logits = self.model(**enc).logits
        probs = torch.softmax(logits, -1)
        scores_by_window, ids_by_window = probs.max(-1)
        found = []
        for offsets, ids, scores in zip(offsets_by_window, ids_by_window.tolist(), scores_by_window.tolist()):
            ents, cur = [], None
            for (s, e), i, sc in zip(offsets, ids, scores):
                if s == e:
                    continue
                tag = ID2LABEL[i]
                if tag == "O":
                    cur = None
                    continue
                pre, typ = tag.split("-", 1)
                if pre == "B" or cur is None or cur["type"] != typ:
                    cur = {"type": typ, "start": s, "end": e, "scores": [sc]}
                    ents.append(cur)
                else:
                    cur["end"] = e
                    cur["scores"].append(sc)
            for entity in ents:
                raw = line[entity["start"]:entity["end"]]
                start = entity["start"] + len(raw) - len(raw.lstrip())
                end = entity["end"] - (len(raw) - len(raw.rstrip()))
                if end > start:
                    found.append({"text": line[start:end], "type": entity["type"],
                                  "start": start + offset, "end": end + offset,
                                  "score": round(sum(entity["scores"]) / len(entity["scores"]), 4)})

        # Merge duplicate/partial predictions for the same entity in overlap.
        found.sort(key=lambda entity: (entity["type"], entity["start"], entity["end"]))
        merged = []
        for entity in found:
            if (merged and merged[-1]["type"] == entity["type"] and
                    entity["start"] < merged[-1]["end"]):
                previous = merged[-1]
                previous["end"] = max(previous["end"], entity["end"])
                previous["text"] = line[previous["start"] - offset:previous["end"] - offset]
                previous["score"] = round(max(previous["score"], entity["score"]), 4)
            else:
                merged.append(entity)
        return sorted(merged, key=lambda entity: entity["start"])

    def detect(self, text):
        out = []
        for m in re.finditer(r"[^\n]+", text):   # lignes puis fenêtres tokenizer chevauchantes
            if m.group().strip():
                out += self._detect_line(m.group(), m.start())
        return out

if __name__ == "__main__":
    d = Detector(sys.argv[1])
    print(json.dumps(d.detect(sys.argv[2]), ensure_ascii=False, indent=2))
