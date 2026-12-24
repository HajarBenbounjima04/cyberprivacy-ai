"""API locale de l'extension. Lancer : python api.py (écoute uniquement sur 127.0.0.1)."""
import os
import secrets

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel

from src.app_utils import (TYPE_LABELS, InputError, check_text, combine_with_rules,
                           find_manual_entities, label_of, type_of_label)
from src.privacy.masking import mask_text
from src.privacy.residual_filter import check_residuals, regex_detections

TOKEN = os.getenv("CYBERPRIVACY_TOKEN") or secrets.token_urlsafe(16)
RULES_ONLY = os.getenv("CYBERPRIVACY_RULES_ONLY") == "1"
MODEL_DIR = os.getenv("CYBERPRIVACY_MODEL_DIR", "models/distilcamembert")
detector = None

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])


class Added(BaseModel):
    value: str
    label: str


class Request(BaseModel):
    text: str
    excluded: list[str] = []
    added: list[Added] = []


def detect(text: str):
    global detector
    if RULES_ONLY:
        return []
    if detector is None:
        from src.ner.predict import Detector
        detector = Detector(MODEL_DIR)
    return detector.detect(text)


@app.post("/analyze")
def analyze(req: Request, x_token: str = Header("")):
    if not secrets.compare_digest(x_token.encode(), TOKEN.encode()):
        raise HTTPException(401, "Jeton incorrect.")
    try:
        text = check_text(req.text)
    except InputError as exc:
        raise HTTPException(400, str(exc))
    try:
        entities = combine_with_rules(detect(text), text)
    except Exception:
        raise HTTPException(503, "Détection indisponible : rien n'est validé.")
    # Les données trouvées par les règles restent toujours masquées.
    kept = [e for e in entities if e["source"] == "règle" or e["text"] not in req.excluded]
    for item in req.added:
        if item.label not in TYPE_LABELS.values():
            raise HTTPException(400, "Type inconnu.")
        extra = find_manual_entities(text, item.value, type_of_label(item.label))
        if not extra:
            raise HTTPException(400, "Texte à ajouter introuvable.")
        kept += extra
    mask = mask_text(text, kept + regex_detections(text))
    check = check_residuals(mask.masked_text)
    return {"masked_text": mask.masked_text, "allowed": check.allowed,
            "labels": list(TYPE_LABELS.values()),
            "entities": [{"text": e["text"], "label": label_of(e["type"]),
                          "locked": e["source"] == "règle"} for e in entities]}


if __name__ == "__main__":
    import uvicorn
    print(f"Jeton à coller dans l'extension : {TOKEN}")
    if RULES_ONLY:
        print("ATTENTION : règles seulement, les noms et adresses ne sont pas détectés.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
