import json, re, sys
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from src.common.labels import ID2LABEL

class Detector:
    """detect(text) -> [{"text","type","start","end","score"}] (offsets dans le texte complet).
    Le score = probabilité moyenne des tokens (NON calibrée, ce n'est pas une certitude)."""
    def __init__(self, model_dir, max_length=256):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
        self.max_length = max_length

    @torch.no_grad()
    def _detect_line(self, line, offset):
        enc = self.tok(line, truncation=True, max_length=self.max_length,
                       return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        probs = torch.softmax(self.model(**enc).logits[0], -1)
        scores, ids = probs.max(-1)
        ents, cur = [], None
        for (s, e), i, sc in zip(offsets, ids.tolist(), scores.tolist()):
            if s == e: continue
            tag = ID2LABEL[i]
            if tag == "O": cur = None; continue
            pre, typ = tag.split("-", 1)
            if pre == "B" or cur is None or cur["type"] != typ:
                cur = {"type": typ, "start": s, "end": e, "scores": [sc]}; ents.append(cur)
            else:
                cur["end"] = e; cur["scores"].append(sc)
        res = []
        for c in ents:
            raw = line[c["start"]:c["end"]]
            st = c["start"] + len(raw) - len(raw.lstrip())
            en = c["end"] - (len(raw) - len(raw.rstrip()))
            res.append({"text": line[st:en], "type": c["type"], "start": st + offset, "end": en + offset,
                        "score": round(sum(c["scores"]) / len(c["scores"]), 4)})
        return res

    def detect(self, text):
        out = []
        for m in re.finditer(r"[^\n]+", text):   # traitement ligne par ligne (limite 256 tokens/ligne)
            if m.group().strip():
                out += self._detect_line(m.group(), m.start())
        return out

if __name__ == "__main__":
    d = Detector(sys.argv[1])
    print(json.dumps(d.detect(sys.argv[2]), ensure_ascii=False, indent=2))
