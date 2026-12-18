import itertools, json, sys
from collections import Counter
from pathlib import Path
from src.common.labels import ENTITY_TYPES

NAMES = ["train", "val", "test", "test_ood"]
EXEMPT = {"MEDICAL"}  # vocabulaire fermé

def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def check(data_dir="data/processed", verbose=False):
    data = {n: load(f"{data_dir}/{n}.jsonl") for n in NAMES}
    problems = []
    for n, exs in data.items():
        for ex in exs:
            for e in ex["entities"]:
                if ex["text"][e["start"]:e["end"]] != e["text"]:
                    problems.append(f"Span incohérent : {ex['id']}")
    texts = {n: {ex["text"] for ex in exs} for n, exs in data.items()}
    ents = {n: {(e["label"], e["text"]) for ex in exs for e in ex["entities"] if e["label"] not in EXEMPT}
            for n, exs in data.items()}
    for a, b in itertools.combinations(NAMES, 2):
        if texts[a] & texts[b]: problems.append(f"Textes identiques entre {a} et {b}")
        common = ents[a] & ents[b]
        if common: problems.append(f"{len(common)} entités communes entre {a} et {b} (ex: {next(iter(common))})")
    if verbose:
        for n, exs in data.items():
            c = Counter(e["label"] for ex in exs for e in ex["entities"])
            print(f"\n== {n} : {len(exs)} documents, {sum(c.values())} entités")
            for t in ENTITY_TYPES: print(f"   {t:16s} {c.get(t, 0)}")
    return problems

if __name__ == "__main__":
    p = check(verbose=True)
    print("\nPROBLÈMES :" if p else "\nOK : aucune fuite, annotations cohérentes.")
    for x in p: print(" -", x)
    sys.exit(1 if p else 0)
