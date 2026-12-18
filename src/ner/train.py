import argparse, json
from pathlib import Path
import numpy as np, torch
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed)
from src.common.labels import LABELS, ID2LABEL, LABEL2ID
from src.ner.data import NerDataset

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    y_true, y_pred = [], []
    for pr, lb in zip(preds, p.label_ids):
        keep = lb != -100
        y_true.append([ID2LABEL[int(x)] for x in lb[keep]])
        y_pred.append([ID2LABEL[int(x)] for x in pr[keep]])
    return {"precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    train = NerDataset(f"{a.data}/train.jsonl", tok)
    val = NerDataset(f"{a.data}/val.jsonl", tok)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    out = Path("models") / a.name
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=32, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", seed=a.seed,
        fp16=torch.cuda.is_available(), report_to="none", logging_steps=50)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorForTokenClassification(tok),
                      processing_class=tok, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(out)); tok.save_pretrained(str(out))

    rep = Path("reports/metrics") / a.name; rep.mkdir(parents=True, exist_ok=True)
    (rep / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    (rep / "config.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    print("Modèle sauvegardé dans", out)

if __name__ == "__main__":
    main()
