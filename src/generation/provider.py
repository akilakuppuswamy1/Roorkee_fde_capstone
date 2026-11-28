"""Secret-safe stdlib OpenRouter adapter. One HTTP attempt, no redirects/retries."""
import json
import os
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .contracts import DEFAULT_MODEL, ProviderFailure

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT_SECONDS = 2.5
MAX_TOKENS = 400
MAX_RESPONSE_BYTES = 128_000


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenRouterProvider:
    def __init__(self, *, opener=None):
        model = os.environ.get("MODEL_NAME", DEFAULT_MODEL)
        self._configuration_valid = bool(re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,160}", model))
        self.model_id = model if self._configuration_valid else DEFAULT_MODEL
        self._open = opener if opener is not None else build_opener(_NoRedirect()).open

    def complete(self, system: str, user: str) -> str:
        if not self._configuration_valid:
            raise ProviderFailure("CONFIGURATION_INVALID")
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key.strip():
            raise ProviderFailure("CREDENTIALS_MISSING")
        try:
            request = Request(ENDPOINT, data=json.dumps({
                "model": self.model_id, "temperature": 0, "max_tokens": MAX_TOKENS,
                "stream": False, "response_format": {"type": "json_object"},
                "provider": {"allow_fallbacks": False},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            }).encode("utf-8"), headers={"Authorization": "Bearer " + key,
                                        "Content-Type": "application/json"}, method="POST")
            with self._open(request, timeout=TIMEOUT_SECONDS) as response:
                if response.status == 429:
                    raise ProviderFailure("RATE_LIMITED")
                if response.status != 200:
                    raise ProviderFailure("HTTP_ERROR")
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            if len(payload) > MAX_RESPONSE_BYTES:
                raise ProviderFailure("INVALID_PROVIDER_OUTPUT")
            decoded = json.loads(payload.decode("utf-8"))
            if not isinstance(decoded, dict) or "error" in decoded:
                raise ProviderFailure("PROVIDER_ERROR")
            if decoded.get("model") != self.model_id:
                raise ProviderFailure("MODEL_MISMATCH")
            choices = decoded.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise ProviderFailure("INVALID_PROVIDER_OUTPUT")
            choice = choices[0]
            if choice.get("finish_reason") != "stop":
                raise ProviderFailure("INVALID_PROVIDER_OUTPUT")
            message = choice["message"]
            if message.get("tool_calls") or message.get("refusal"):
                raise ProviderFailure("INVALID_PROVIDER_OUTPUT")
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                raise ProviderFailure("INVALID_PROVIDER_OUTPUT")
            return content
        except ProviderFailure:
            raise
        except HTTPError as exc:
            raise ProviderFailure("RATE_LIMITED" if exc.code == 429 else "HTTP_ERROR") from None
        except (TimeoutError, socket.timeout):
            raise ProviderFailure("TIMEOUT") from None
        except URLError as exc:
            raise ProviderFailure("TIMEOUT" if isinstance(exc.reason, TimeoutError) else "NETWORK_ERROR") from None
        except OSError:
            raise ProviderFailure("NETWORK_ERROR") from None
        except Exception:
            raise ProviderFailure("INVALID_PROVIDER_OUTPUT") from None
