from src.privacy.residual_filter import regex_detections


def found(text):
    return [(r["type"], r["text"]) for r in regex_detections(text)]


def test_email_and_ip_at_end_of_sentence_are_detected():
    assert ("EMAIL", "a.b@exemple.ma") in found("Écrire à a.b@exemple.ma.")
    assert ("EMAIL", "a.b@exemple.ma") in found("Écrire à a.b@exemple.ma")
    assert ("IP", "192.168.10.25") in found("Adresse : 192.168.10.25.")


def test_email_boundaries_still_strict():
    assert found("mot@exemple.ma.fr")[0][1] == "mot@exemple.ma.fr"
    assert not [x for x in found("version 1.2.3.4.5") if x[0] == "IP"]
