import argparse, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from seqeval.metrics import classification_report
from seqeval.metrics.sequence_labeling import get_entities
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForTokenClassification, AutoTokenizer
from src.common.labels import ENTITY_TYPES, ID2LABEL
from src.ner.data import encode, read_jsonl

def to_class(tag): return "O" if tag == "O" else tag.split("-", 1)[1]

def evaluate(model_dir, data_path, out_dir, tok, model, device):
    y_true, y_pred, errors = [], [], []
    for ex in read_jsonl(data_path):
        enc = encode(ex, tok)
        ids = torch.tensor([enc["input_ids"]], device=device)
        mask = torch.tensor([enc["attention_mask"]], device=device)
        with torch.no_grad():
            pred = model(input_ids=ids, attention_mask=mask).logits[0].argmax(-1).tolist()
        keep = [i for i, l in enumerate(enc["labels"]) if l != -100]
        t = [ID2LABEL[enc["labels"][i]] for i in keep]
        p = [ID2LABEL[pred[i]] for i in keep]
        toks = [enc["input_ids"][i] for i in keep]
        y_true.append(t); y_pred.append(p)
        g, q = set(get_entities(t)), set(get_entities(p))
        for kind, S in (("FN_manque", g - q), ("FP_en_trop", q - g)):
            for lab, s, e in S:
                errors.append({"id": ex["id"], "erreur": kind, "type": lab,
                               "span": tok.decode(toks[s:e + 1]), "texte": ex["text"]})
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, output_dict=True, digits=4)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    df = pd.DataFrame(report).T.round(4); df.to_csv(out / "report.csv"); print(df.to_string())

    classes = ["O"] + ENTITY_TYPES
    ft = [to_class(x) for s in y_true for x in s]; fp = [to_class(x) for s in y_pred for x in s]
    cm = confusion_matrix(ft, fp, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / "confusion_matrix.csv")
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9)); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                                 color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title("Matrice de confusion (niveau token)")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)
    pd.DataFrame(errors).to_csv(out / "errors.csv", index=False, encoding="utf-8")
    print(f"-> {len(errors)} erreurs d'entités enregistrées dans {out}/errors.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "test_ood"])
    ap.add_argument("--data", default="data/processed")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(a.model).to(device).eval()
    for s in a.splits:
        print(f"\n===== {a.name} / {s} =====")
        evaluate(a.model, f"{a.data}/{s}.jsonl", f"reports/metrics/{a.name}/{s}", tok, model, device)
