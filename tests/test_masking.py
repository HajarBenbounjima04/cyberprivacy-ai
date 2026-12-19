from src.privacy.masking import mask_text


def entity(text, kind, start):
    return {"text": text, "type": kind, "start": start, "end": start + len(text), "score": .99}


def test_masks_multiple_and_repeated_values():
    text = "Mail a@b.com; encore a@b.com, tel 0612345678."
    detections = [entity("a@b.com", "EMAIL", 5), entity("a@b.com", "EMAIL", 21),
                  entity("0612345678", "TELEPHONE", 34)]
    result = mask_text(text, detections)
    assert result.masked_text == "Mail [EMAIL_1]; encore [EMAIL_1], tel [TELEPHONE_1]."
    assert result.token_to_value == {"[EMAIL_1]": "a@b.com", "[TELEPHONE_1]": "0612345678"}


def test_sensitive_and_invalid_or_overlapping_spans():
    text = "VIH AB123456"
    result = mask_text(text, [entity("VIH", "MEDICAL", 0), entity("AB123456", "CIN", 4),
                              entity("123456", "CIN", 6), entity("wrong", "NOM", 0)])
    assert result.masked_text == "[MEDICAL_1] [CIN_1]"
    assert len(result.rejected) == 2
