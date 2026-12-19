from src.privacy.pipeline import run_privacy_pipeline


class FakeLLM:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, document, question):
        self.calls.append((prompt, document, question))
        return "Le contact est [EMAIL_1]."


def ent(text, kind, start):
    return {"text": text, "type": kind, "start": start, "end": start + len(text), "score": .9}


def test_clean_masked_payload_calls_llm_with_only_masked_content():
    fake = FakeLLM()
    result = run_privacy_pipeline("Contact: a@example.com", "Qui contacter ?",
                                  [ent("a@example.com", "EMAIL", 9)], llm=fake)
    assert result.allowed and result.answer
    assert len(fake.calls) == 1
    assert "a@example.com" not in repr(fake.calls[0])


def test_regex_masks_residual_in_question_before_call():
    fake = FakeLLM()
    result = run_privacy_pipeline("Document sans donnée.", "Écris à a@example.com", [], llm=fake)
    assert result.allowed is True
    assert result.masked_question == "Écris à [EMAIL_1]"
    assert "a@example.com" not in fake.calls[0][2]


def test_residual_in_document_and_llm_unavailable():
    fake = FakeLLM()
    blocked = run_privacy_pipeline("Téléphone 0612345678", "Résume.", [], llm=fake)
    assert blocked.allowed and blocked.masked_text == "Téléphone [TELEPHONE_1]"
    assert "0612345678" not in fake.calls[0][1]
    failed = run_privacy_pipeline("Texte neutre", "Résume.", [], llm=lambda *_: (_ for _ in ()).throw(RuntimeError("private text")))
    assert failed.allowed and failed.answer is None
    assert failed.errors == ["Le service LLM est indisponible."]


def test_invalid_ner_span_blocks_llm_call():
    fake = FakeLLM()
    result = run_privacy_pipeline("Nom: Khawla", "Résume.", [ent("wrong", "NOM", 5)], llm=fake)
    assert not result.allowed
    assert fake.calls == []


def test_regex_rules_mask_structured_data_missed_by_ner():
    fake = FakeLLM()
    result = run_privacy_pipeline("Téléphone 0612345678", "Que contient le document ?", [], llm=fake)
    assert result.allowed
    assert result.masked_text == "Téléphone [TELEPHONE_1]"
    assert "0612345678" not in fake.calls[0][1]
