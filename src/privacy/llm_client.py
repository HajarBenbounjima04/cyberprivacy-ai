"""Client HTTP local pour Ollama."""

import json
import os
import socket
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMError(RuntimeError):
    """Safe-to-display LLM failure; contains no request content."""


class OllamaClient:
    def __init__(self, endpoint: str | None = None, model: str | None = None,
                 timeout: float = 120.0):
        self.endpoint = (endpoint or os.getenv(
            "CYBERPRIVACY_OLLAMA_ENDPOINT",
            "http://localhost:11434/v1/chat/completions",
        )).rstrip("/")
        self.model = model or os.getenv("CYBERPRIVACY_OLLAMA_MODEL", "llama3.2:3b")
        self.timeout = timeout

    @staticmethod
    def is_allowed_local_endpoint(endpoint: str) -> bool:
        try:
            parsed = urlparse(endpoint)
        except (TypeError, ValueError):
            return False
        return (
            parsed.scheme == "http"
            and parsed.hostname in ("localhost", "127.0.0.1")
            and parsed.username is None
            and parsed.password is None
        )

    def complete(self, system_prompt: str, document: str, question: str) -> str:
        if not self.model:
            raise LLMError("Modèle Ollama non configuré.")
        if not self.is_allowed_local_endpoint(self.endpoint):
            raise LLMError("Adresse Ollama non autorisée : utilisez localhost ou 127.0.0.1.")
        payload = {"model": self.model, "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Document masqué:\n{document}\n\nQuestion masquée:\n{question}"}],
            "temperature": 0}
        headers = {"Content-Type": "application/json", "User-Agent": "CyberPrivacyAI/0.1"}
        request = Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            answer = body["choices"][0]["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise LLMError("Le modèle a renvoyé une réponse vide ou invalide.")
            return answer.strip()
        except LLMError:
            raise
        except HTTPError as exc:
            if exc.code == 404:
                raise LLMError(f"Modèle Ollama non installé. Lancez « ollama pull {self.model} ».") from None
            if exc.code in (502, 503):
                raise LLMError("Ollama ne semble pas démarré. Lancez « ollama serve ».") from None
            raise LLMError(f"Échec de l'API Ollama (HTTP {exc.code}).") from None
        except (TimeoutError, socket.timeout):
            raise LLMError("Délai dépassé : Ollama n'a pas répondu dans les 120 secondes.") from None
        except URLError:
            raise LLMError("Ollama ne semble pas démarré. Lancez « ollama serve ».") from None
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            raise LLMError("Ollama est indisponible ou a renvoyé une réponse invalide.") from None
