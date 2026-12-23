import json
from pathlib import Path

import pytest

from src.app_utils import (InputError, badges_html, build_report, check_text, combine_with_rules,
                           extract_text, find_manual_entities, highlight_html, label_of,
                           load_metrics, low_detection_warning, mask_question, merge_entities,
                           report_csv, reidentify, risk_level, select_entities, sort_for_review,
                           summarize, type_of_label)
from src.privacy.masking import mask_text


def ent(text, kind, start, score=0.99, **kw):
    return {"text": text, "type": kind, "start": start, "end": start + len(text), "score": score, **kw}


# ---------------------------------------------------------------- entrées
def test_txt_ok_and_empty():
    assert extract_text("a.txt", "Bonjour".encode()) == "Bonjour"
    for bad in (b"", b"  \n "):
        with pytest.raises(InputError):
            extract_text("a.txt", bad)


def test_bad_format_invalid_pdf_too_long():
    with pytest.raises(InputError):
        extract_text("a.docx", b"x")
    with pytest.raises(InputError):
        extract_text("a.pdf", b"pas un pdf")
    with pytest.raises(InputError):
        check_text("a" * 20001)


# ---------------------------------------------------------------- entités
def test_manual_entities_and_merge():
    text = "Sara écrit à Sara."
    found = find_manual_entities(text, "Sara", "NOM")
    assert [(e["start"], e["end"]) for e in found] == [(0, 4), (13, 17)]
    assert find_manual_entities(text, "x", "NOM") == []
    base = [ent("Sara", "NOM", 0)]
    assert len(merge_entities(base, found)) == 2


def test_sort_for_review_least_sure_first():
    a, b = ent("a", "NOM", 5, 0.99), ent("b", "NOM", 1, 0.60)
    assert sort_for_review([a, b])[0] is b


def test_select_entities_does_not_mutate():
    ents = [ent("a", "NOM", 0), ent("b", "CIN", 2)]
    out = select_entities(ents, [False, True], ["NOM", "PASSEPORT"])
    assert [e["type"] for e in out] == ["PASSEPORT"] and ents[1]["type"] == "CIN"
    with pytest.raises(ValueError):
        select_entities(ents, [True], ["NOM"])


def test_combine_with_rules_adds_regex_with_source():
    text = "Contact : a@b.ma"
    out = combine_with_rules([], text)
    assert out and out[0]["source"] == "règle" and out[0]["type"] == "EMAIL"
    same = combine_with_rules([ent("a@b.ma", "EMAIL", 10)], text)
    assert len(same) == 1 and same[0]["source"] == "modèle"


def test_labels_roundtrip():
    assert label_of("TELEPHONE") == "Téléphone" and type_of_label("Téléphone") == "TELEPHONE"
    assert label_of("INCONNU") == "INCONNU"


def test_summarize_and_risk():
    assert summarize([{"type": "NOM"}, {"type": "NOM"}, {"type": "IP"}]) == {"IP": 1, "NOM": 2}
    assert risk_level([])[0] == "Aucun"
    assert risk_level([{"type": "NOM"}])[0] == "Faible"
    assert risk_level([{"type": "NOM"}] * 3)[0] == "Moyen"
    assert risk_level([{"type": "MEDICAL"}])[0] == "Élevé"
    assert risk_level([{"type": "NOM"}] * 10)[0] == "Élevé"


def test_low_detection_warning():
    assert low_detection_warning("a" * 2000, []) is not None
    assert low_detection_warning("a" * 2000, [1, 2]) is None
    assert low_detection_warning("court", []) is None


# ---------------------------------------------------------------- affichage
def test_html_is_escaped():
    text = "<script>alert(1)</script> Sara"
    spans = [{"start": text.index("Sara"), "end": len(text), "type": "NOM"}]
    out = highlight_html(text, spans)
    assert "<script>" not in out and "&lt;script&gt;" in out and "<mark" in out
    assert "<script>" not in badges_html("<script>x</script> [NOM_1]") and "[NOM_1]" in badges_html("[NOM_1]")


# ---------------------------------------------------------------- questions / réponses
def test_mask_question_reuses_document_tokens_and_avoids_collisions():
    doc = "Salma Bennani et Karim Idrissi."
    ents = [ent("Salma Bennani", "NOM", 0), ent("Karim Idrissi", "NOM", 18)]
    mapping = mask_text(doc, ents).token_to_value          # [NOM_1]=Salma, [NOM_2]=Karim
    masked, new_map = mask_question("Que fait Karim Idrissi ?", [ent("Karim Idrissi", "NOM", 9)], mapping)
    assert masked == "Que fait [NOM_2] ?"                  # et non [NOM_1]
    masked2, map2 = mask_question("Et Nadia Fassi ?", [ent("Nadia Fassi", "NOM", 3)], new_map)
    assert masked2 == "Et [NOM_3] ?" and map2["[NOM_3]"] == "Nadia Fassi"


def test_mask_question_catches_known_value_missed_by_ner_any_case():
    mapping = {"[NOM_1]": "Salma Bennani"}
    masked, _ = mask_question("que veut salma bennani ?", [], mapping)
    assert masked == "que veut [NOM_1] ?"


def test_mask_question_regex_and_no_leak():
    masked, mp = mask_question("Appelle 0612345678 ?", [], {})
    assert "0612345678" not in masked and mp["[TELEPHONE_1]"] == "0612345678"


def test_reidentify_is_local_and_keeps_unknown_tokens():
    assert reidentify("[NOM_1] écrit à [EMAIL_9]", {"[NOM_1]": "Salma"}) == "Salma écrit à [EMAIL_9]"


# ---------------------------------------------------------------- rapport
def test_report_has_no_real_values():
    detected = [ent("Salma Bennani", "NOM", 0), ent("0612345678", "TELEPHONE", 20)]
    rep = build_report(document="x.txt", text_length=50, detected=detected, kept=detected[:1],
                       total_masked=1, manual_count=0, residuals=0, risk="Faible", prompt="B",
                       mode="Modèle NER", sends=1, blocked=0, timings={"detection_s": 1.234, "llm_s": [1.0, 2.0]})
    dumped = json.dumps(rep, ensure_ascii=False) + report_csv(rep)
    assert "Salma" not in dumped and "0612345678" not in dumped
    assert rep["decochees_par_utilisateur"] == 1 and rep["duree_moyenne_llm_s"] == 1.5


# ---------------------------------------------------------------- évaluation
def test_load_metrics_missing_and_real(tmp_path):
    assert load_metrics(str(tmp_path / "absent")) is None
    if Path("reports/metrics/comparison.csv").exists():
        m = load_metrics("reports/metrics")
        assert m["comparison"] and m["models"]
