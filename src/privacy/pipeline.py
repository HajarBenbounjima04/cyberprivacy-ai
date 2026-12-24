"""Privacy-first orchestration from supplied NER detections to LLM response."""

from dataclasses import dataclass, field
from typing import Any

from .llm_client import LLMError, OllamaClient
from .masking import mask_text
from .prompts import PROMPTS
from .residual_filter import ResidualCheck, check_residuals, regex_detections


@dataclass
class PipelineResult:
    masked_text: str
    masked_question: str
    entities: list[dict[str, Any]]
    document_check: ResidualCheck
    question_check: ResidualCheck
    payload_check: ResidualCheck
    allowed: bool
    answer: str | None = None
    errors: list[str] = field(default_factory=list)


def run_privacy_pipeline(text: str, question: str, entities: list[dict[str, Any]],
                         question_entities: list[dict[str, Any]] | None = None,
                         llm: Any | None = None, prompt: str = "B") -> PipelineResult:
    """Mask and inspect every outbound field; call the LLM only when clean.

    NER is injected so callers can use src.ner.predict.Detector without making
    this module import heavy ML dependencies. Question detections may also be
    injected; regex checks remain mandatory either way.
    """
    def combine(ner_entities: list[dict[str, Any]] | None, source: str) -> list[dict[str, Any]]:
        combined = list(ner_entities or [])
        exact_spans = {(e.get("start"), e.get("end"), e.get("text")) for e in combined}
        for rule_entity in regex_detections(source):
            key = (rule_entity["start"], rule_entity["end"], rule_entity["text"])
            if key not in exact_spans:
                combined.append(rule_entity)
        return combined

    # Regex rules provide additional masking for structured data the NER missed.
    doc = mask_text(text, combine(entities, text))
    q = mask_text(question, combine(question_entities, question))
    doc_check = check_residuals(doc.masked_text)
    q_check = check_residuals(q.masked_text)
    prompt_text = PROMPTS.get(prompt)
    if prompt_text is None:
        raise ValueError("prompt doit valoir 'A' ou 'B'")
    outbound = f"{prompt_text}\n\nDocument masqué:\n{doc.masked_text}\n\nQuestion masquée:\n{q.masked_text}"
    payload_check = check_residuals(outbound)
    # Un chevauchement NER/regex est résolu par mask_text (la plus longue détection
    # l'emporte) ; seul un span réellement invalide bloque l'envoi.
    def invalid(rejected):
        return [r for r in rejected if r.get("reason") == "détection invalide"]
    allowed = (not invalid(doc.rejected) and not invalid(q.rejected) and doc_check.allowed and
               q_check.allowed and payload_check.allowed)
    result = PipelineResult(doc.masked_text, q.masked_text, doc.accepted,
                            doc_check, q_check, payload_check, allowed)
    if not allowed:
        result.errors.append("Envoi bloqué : détection invalide ou résidu détecté dans le contenu sortant.")
        return result
    client = llm or OllamaClient()
    try:
        if hasattr(client, "complete"):
            result.answer = client.complete(prompt_text, doc.masked_text, q.masked_text)
        else:
            result.answer = client(prompt_text, doc.masked_text, q.masked_text)
        if not isinstance(result.answer, str) or not result.answer.strip():
            raise LLMError("Le modèle a renvoyé une réponse vide ou invalide.")
        # Vérifier que la réponse du LLM ne contient pas de données sensibles
        answer_check = check_residuals(result.answer)

        if not answer_check.allowed:
            result.answer = None
            result.errors.append(
                "Réponse bloquée : des données sensibles potentielles "
                "ont été détectées dans la réponse du LLM."
            )
    except Exception as exc:
        # Do not expose arbitrary provider exception text; it may contain prompts.
        result.answer = None
        result.errors.append(str(exc) if isinstance(exc, LLMError) else "Le service LLM est indisponible.")
    return result
