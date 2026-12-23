"""Fonctions de l'application (partie 3), testables sans Streamlit ni torch."""

import csv
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from src.privacy.masking import mask_text
from src.privacy.residual_filter import regex_detections

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 Mo
MAX_CHARS = 20000

TYPE_LABELS = {
    "NOM": "Nom", "EMAIL": "E-mail", "TELEPHONE": "Téléphone", "CIN": "CIN",
    "PASSEPORT": "Passeport", "ADRESSE": "Adresse", "IBAN": "IBAN",
    "CARTE_BANCAIRE": "Carte bancaire", "MEDICAL": "Donnée médicale",
    "DATE_NAISSANCE": "Date", "CNSS": "N° CNSS", "IP": "Adresse IP", "PLAQUE": "Plaque",
}
LABEL_TO_TYPE = {v: k for k, v in TYPE_LABELS.items()}
_PALETTE = ["rgba(31,111,235,.28)", "rgba(46,160,67,.30)", "rgba(219,109,40,.30)",
            "rgba(163,113,247,.30)", "rgba(248,81,73,.28)", "rgba(210,153,34,.32)"]
TYPE_COLORS = {t: _PALETTE[i % len(_PALETTE)] for i, t in enumerate(TYPE_LABELS)}
DEFAULT_COLOR = "rgba(128,128,128,.30)"
HIGH_SENSITIVITY = {"MEDICAL", "IBAN", "CARTE_BANCAIRE", "CIN", "PASSEPORT", "CNSS"}
TOKEN_RE = re.compile(r"\[([A-Z_]+)_(\d+)\]")


class InputError(ValueError):
    """Erreur d'entrée affichable à l'utilisateur."""


def label_of(kind: str) -> str:
    return TYPE_LABELS.get(kind, kind)


def type_of_label(label: str) -> str:
    return LABEL_TO_TYPE.get(label, label)


# ------------------------------------------------------------------ Entrées
def extract_text(filename: str, data: bytes) -> str:
    """Retourne le texte d'un TXT ou d'un PDF textuel, ou lève InputError."""
    if not data:
        raise InputError("Le fichier est vide.")
    if len(data) > MAX_FILE_BYTES:
        raise InputError("Le fichier dépasse 2 Mo.")
    name = (filename or "").lower()
    if name.endswith(".txt"):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    elif name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise InputError("Le PDF est protégé par un mot de passe.")
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except InputError:
            raise
        except ImportError:
            raise InputError("Lecture PDF indisponible : installer pypdf.") from None
        except Exception:
            raise InputError("PDF illisible ou invalide.") from None
    else:
        raise InputError("Format non pris en charge : utiliser .txt ou .pdf.")
    return check_text(text)


def check_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InputError("Aucun texte à analyser (fichier sans texte extractible ou saisie vide).")
    if len(text) > MAX_CHARS:
        raise InputError(f"Texte trop long ({len(text)} caractères, maximum {MAX_CHARS}).")
    return text


# ------------------------------------------------------------------ Entités
def tag_entities(entities: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    return [{**e, "source": source} for e in entities]


def combine_with_rules(model_entities: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Entités du modèle + règles regex (les règles sont toujours appliquées par le pipeline)."""
    out = tag_entities(model_entities, "modèle")
    seen = {(e["start"], e["end"], e["text"]) for e in out}
    for r in regex_detections(text):
        if (r["start"], r["end"], r["text"]) not in seen:
            out.append({**r, "source": "règle"})
    return sort_for_review(out)


def sort_for_review(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Les moins sûres d'abord (les règles et ajouts manuels valent 1.0)."""
    return sorted(entities, key=lambda e: (e.get("score", 1.0), e["start"], e["end"]))


def find_manual_entities(text: str, value: str, kind: str) -> list[dict[str, Any]]:
    value = (value or "").strip()
    if len(value) < 2:
        return []
    return [{"text": text[m.start():m.end()], "type": kind, "start": m.start(),
             "end": m.end(), "score": 1.0, "source": "manuel"}
            for m in re.finditer(re.escape(value), text)]


def merge_entities(base: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {(e["start"], e["end"]) for e in base}
    out = list(base)
    for e in extra:
        if (e["start"], e["end"]) not in seen:
            out.append(e)
            seen.add((e["start"], e["end"]))
    return sort_for_review(out)


def select_entities(entities: list[dict[str, Any]], keep: list[bool],
                    types: list[str]) -> list[dict[str, Any]]:
    """Applique la validation humaine : lignes cochées et types corrigés."""
    if not (len(entities) == len(keep) == len(types)):
        raise ValueError("Tailles incohérentes.")
    return [{**e, "type": t} for e, k, t in zip(entities, keep, types) if k]


def summarize(entities: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in entities:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    return dict(sorted(counts.items()))


def risk_level(entities: list[dict[str, Any]]) -> tuple[str, str]:
    """Niveau de risque du document, règle simple et explicable."""
    n = len(entities)
    if n == 0:
        return "Aucun", "Aucune donnée personnelle détectée."
    high = [e for e in entities if e["type"] in HIGH_SENSITIVITY]
    if high:
        return "Élevé", f"{len(high)} donnée(s) très sensible(s) : santé, identifiant ou bancaire."
    if n >= 10:
        return "Élevé", f"{n} données personnelles dans un seul document."
    if n >= 3:
        return "Moyen", f"{n} données personnelles courantes."
    return "Faible", f"{n} donnée(s) personnelle(s) courante(s)."


def low_detection_warning(text: str, entities: list[dict[str, Any]]) -> str | None:
    if len(text) >= 1500 and len(entities) <= 1:
        return ("Peu de données détectées pour un texte aussi long : relisez attentivement "
                "avant de valider, le modèle a peut-être manqué des informations.")
    return None


# ------------------------------------------------------------------ Affichage
def highlight_html(text: str, spans: list[dict[str, Any]]) -> str:
    """Texte original avec les données surlignées (tout est échappé)."""
    out, cur = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        out.append(html.escape(text[cur:s["start"]]))
        color = TYPE_COLORS.get(s["type"], DEFAULT_COLOR)
        out.append(f'<mark style="background:{color};border-radius:4px;padding:0 3px;color:inherit" '
                   f'title="{html.escape(label_of(s["type"]))}">{html.escape(text[s["start"]:s["end"]])}</mark>')
        cur = s["end"]
    out.append(html.escape(text[cur:]))
    return "".join(out).replace("\n", "<br>")


def badges_html(masked_text: str) -> str:
    """Texte masqué avec les balises affichées comme des badges."""
    out, cur = [], 0
    for m in TOKEN_RE.finditer(masked_text):
        out.append(html.escape(masked_text[cur:m.start()]))
        color = TYPE_COLORS.get(m.group(1), DEFAULT_COLOR)
        out.append(f'<span style="background:{color};border-radius:10px;padding:1px 8px;'
                   f'font-size:.85em;font-weight:600">{html.escape(m.group())}</span>')
        cur = m.end()
    out.append(html.escape(masked_text[cur:]))
    return "".join(out).replace("\n", "<br>")


# ------------------------------------------------------------------ Questions et réponses
def mask_question(question: str, detected: list[dict[str, Any]],
                  token_to_value: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Masque la question avec la numérotation du document.

    Une valeur déjà présente dans le document garde sa balise ; une nouvelle valeur reçoit
    la balise suivante du même type, pour éviter toute collision entre question et document.
    Retourne (question masquée, table balise -> valeur complétée). La table reste locale.
    """
    mapping = dict(token_to_value)
    value_to_token, counters = {}, {}
    for tok, val in mapping.items():
        m = TOKEN_RE.fullmatch(tok)
        if not m:
            continue
        value_to_token[(m.group(1), val.lower())] = tok
        counters[m.group(1)] = max(counters.get(m.group(1), 0), int(m.group(2)))
    candidates = list(detected or []) + regex_detections(question)
    for tok, val in mapping.items():  # valeurs connues du document, quelle que soit la casse
        m = TOKEN_RE.fullmatch(tok)
        if m and val:
            for hit in re.finditer(re.escape(val), question, flags=re.IGNORECASE):
                candidates.append({"text": hit.group(), "type": m.group(1),
                                   "start": hit.start(), "end": hit.end(), "score": 1.0})
    accepted = mask_text(question, candidates).accepted
    out, cur = [], 0
    for ent in accepted:
        out.append(question[cur:ent["start"]])
        key = (ent["type"], ent["text"].lower())
        tok = value_to_token.get(key)
        if tok is None:
            counters[ent["type"]] = counters.get(ent["type"], 0) + 1
            tok = f"[{ent['type']}_{counters[ent['type']]}]"
            value_to_token[key] = tok
            mapping[tok] = ent["text"]
        out.append(tok)
        cur = ent["end"]
    out.append(question[cur:])
    return "".join(out), mapping


def reidentify(text: str, token_to_value: dict[str, str]) -> str:
    """Remplace les balises par les vraies valeurs, uniquement pour l'affichage local."""
    return TOKEN_RE.sub(lambda m: token_to_value.get(m.group(), m.group()), text)


# ------------------------------------------------------------------ Rapport
def build_report(*, document: str, text_length: int, detected: list[dict[str, Any]],
                 kept: list[dict[str, Any]], total_masked: int, manual_count: int,
                 residuals: int, risk: str, prompt: str, mode: str, sends: int,
                 blocked: int, timings: dict[str, Any]) -> dict[str, Any]:
    """Rapport de masquage : jamais de valeur réelle, uniquement des comptages."""
    detected_by = {label_of(k): v for k, v in summarize(detected).items()}
    kept_by = {label_of(k): v for k, v in summarize(kept).items()}
    llm = timings.get("llm_s", [])
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "document": document, "longueur_caracteres": text_length,
        "detecteur": mode, "niveau_de_risque": risk,
        "donnees_detectees_par_type": detected_by,
        "donnees_masquees_par_type": kept_by,
        "total_masque": total_masked,
        "ajoutees_manuellement": manual_count,
        "decochees_par_utilisateur": max(0, len(detected) - len(kept)),
        "residus_detectes": residuals,
        "validation_humaine": True,
        "prompt": prompt, "envois_llm": sends, "envois_bloques": blocked,
        "duree_detection_s": round(timings.get("detection_s", 0.0), 2),
        "duree_moyenne_llm_s": round(sum(llm) / len(llm), 2) if llm else None,
        "avertissement": "Le masquage réduit le risque mais ne garantit pas l'anonymisation. "
                         "Ce rapport ne contient aucune valeur personnelle.",
    }


def report_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["type", "detectees", "masquees"])
    det, kept = report["donnees_detectees_par_type"], report["donnees_masquees_par_type"]
    for kind in sorted(set(det) | set(kept)):
        writer.writerow([kind, det.get(kind, 0), kept.get(kind, 0)])
    return buf.getvalue()


# ------------------------------------------------------------------ Évaluation (onglet jury)
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_metrics(root: str = "reports/metrics") -> dict[str, Any] | None:
    """Charge les métriques produites par la partie 1 et 2 ; None si le dossier est absent."""
    base = Path(root)
    if not base.exists():
        return None
    models: dict[str, Any] = {}
    for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        entry: dict[str, Any] = {}
        for split in ("test", "test_ood"):
            rows = _read_csv(model_dir / split / "report.csv")
            for row in rows:
                row["entité"] = row.pop("", "")
            res = model_dir / f"residual_evaluation_{split}.json"
            residual = None
            if res.exists():
                data = json.loads(res.read_text(encoding="utf-8"))
                residual = {k: data[k] for k in ("total_annotated", "masked", "residual",
                                                 "residual_rate_percent", "by_category") if k in data}
            png = model_dir / split / "confusion_matrix.png"
            entry[split] = {"report": rows, "residual": residual,
                            "confusion": str(png) if png.exists() else None}
        models[model_dir.name] = entry
    return {"comparison": _read_csv(base / "comparison.csv"), "models": models,
            "prompts": _read_csv(base / "prompt_comparison.csv")}
