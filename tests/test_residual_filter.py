from src.privacy.residual_filter import check_residuals


def test_structured_residual_is_blocked_without_echoing_value():
    value = "lea@example.com"
    result = check_residuals(f"Email oublié: {value}")
    assert result.allowed is False
    assert result.residuals[0].type == "EMAIL"
    assert value not in result.residuals[0].message


def test_masked_tokens_and_ordinary_text_are_allowed():
    assert check_residuals("Bonjour [EMAIL_1], le résumé est prêt.").allowed
