"""Small OpenAI-compatible HTTP client; works with hosted APIs and local servers."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMError(RuntimeError):
    """Safe-to-display LLM failure; contains no request content."""


class OpenAICompatibleClient:
    def __init__(self, endpoint: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 30.0):
        self.endpoint = (endpoint or os.getenv("CYBERPRIVACY_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions")).rstrip("/")
        self.model = model or os.getenv("CYBERPRIVACY_LLM_MODEL", "")
        self.api_key = api_key if api_key is not None else os.getenv("CYBERPRIVACY_LLM_API_KEY", "")
        self.timeout = timeout

    def complete(self, system_prompt: str, document: str, question: str) -> str:
        if not self.model:
            raise LLMError("Modèle LLM non configuré.")
        if not self.endpoint.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise LLMError("Endpoint LLM non autorisé.")
        payload = {"model": self.model, "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Document masqué:\n{document}\n\nQuestion masquée:\n{question}"}],
            "temperature": 0}
        # Groq's edge may reject urllib's default Python-urllib User-Agent
        # (403); use an explicit application identifier instead.
        headers = {"Content-Type": "application/json", "User-Agent": "CyberPrivacyAI/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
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
            # Expose only the provider's machine-readable error type/code.
            # Never surface its message/body: it could echo request content.
            try:
                details = json.loads(exc.read(4096).decode("utf-8")).get("error", {})
            except (ValueError, UnicodeDecodeError, AttributeError):
                details = {}
            safe_code = details.get("code")
            safe_type = details.get("type")
            suffix = ", ".join(str(value) for value in (safe_code, safe_type) if isinstance(value, str))
            detail = f" ({suffix})" if suffix else ""
            raise LLMError(f"Échec de l'API LLM (HTTP {exc.code}{detail}).") from None
        except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError):
            raise LLMError("Le service LLM est indisponible ou a renvoyé une réponse invalide.") from None
