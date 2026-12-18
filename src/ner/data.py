import json
import torch
from src.common.labels import LABEL2ID

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def encode(example, tokenizer, max_length=256):
    """Aligne les spans (caractères) sur les tokens -> étiquettes BIO (-100 pour tokens spéciaux)."""
    enc = tokenizer(example["text"], truncation=True, max_length=max_length, return_offsets_mapping=True)
    ents, labels, prev = example["entities"], [], None
    for s, e in enc["offset_mapping"]:
        if s == e:
            labels.append(-100); continue
        idx = next((i for i, en in enumerate(ents) if s < en["end"] and e > en["start"]), None)
        if idx is None:
            labels.append(LABEL2ID["O"]); prev = None
        else:
            pre = "I" if idx == prev else "B"
            labels.append(LABEL2ID[f"{pre}-{ents[idx]['label']}"]); prev = idx
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}

class NerDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_length=256):
        self.items = [encode(ex, tokenizer, max_length) for ex in read_jsonl(path)]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]
