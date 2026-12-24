import io
import socket
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from src.privacy.llm_client import LLMError, OllamaClient


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return b'{"choices":[{"message":{"content":"Reponse locale"}}]}'


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:11434/v1/chat/completions",
        "http://127.0.0.1:11434/v1/chat/completions",
    ],
)
def test_allowed_local_endpoints(endpoint):
    assert OllamaClient.is_allowed_local_endpoint(endpoint)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://localhost:11434/v1/chat/completions",
        "http://localhost.example.com:11434/v1/chat/completions",
        "http://127.0.0.1.evil.test/v1/chat/completions",
        "http://user@localhost:11434/v1/chat/completions",
        "ftp://localhost:11434/v1/chat/completions",
    ],
)
def test_rejected_remote_or_malformed_endpoints(endpoint):
    assert not OllamaClient.is_allowed_local_endpoint(endpoint)


def test_complete_uses_no_authorization_header():
    client = OllamaClient()
    with patch("src.privacy.llm_client.urlopen", return_value=FakeResponse()) as urlopen:
        answer = client.complete("Systeme", "[NOM_1]", "Resume.")

    assert answer == "Reponse locale"
    request = urlopen.call_args.args[0]
    assert "Authorization" not in request.headers
    assert client.timeout == 120.0


def test_rejects_endpoint_before_request():
    client = OllamaClient(endpoint="http://example.com/v1/chat/completions")
    with pytest.raises(LLMError, match="Adresse Ollama non autorisée"):
        client.complete("Systeme", "[NOM_1]", "Resume.")


def test_model_not_installed_404():
    client = OllamaClient(model="model-inconnu")
    error = HTTPError(client.endpoint, 404, "Not Found", {}, io.BytesIO(b"{}"))
    with patch("src.privacy.llm_client.urlopen", side_effect=error):
        with pytest.raises(LLMError, match="Modèle Ollama non installé"):
            client.complete("Systeme", "[NOM_1]", "Resume.")


def test_ollama_not_started():
    client = OllamaClient()
    with patch("src.privacy.llm_client.urlopen", side_effect=URLError("refused")):
        with pytest.raises(LLMError, match="Ollama ne semble pas démarré"):
            client.complete("Systeme", "[NOM_1]", "Resume.")


def test_timeout_message():
    client = OllamaClient()
    with patch("src.privacy.llm_client.urlopen", side_effect=socket.timeout()):
        with pytest.raises(LLMError, match="Délai dépassé"):
            client.complete("Systeme", "[NOM_1]", "Resume.")
