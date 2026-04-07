import httpx
import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)


class OllamaClient:
    """
    Async HTTP client for the local Ollama server.

    Ollama runs Llama 3.2 (and other models) fully locally.
    No API key, no cost, no rate limits.

    Usage:
        client = OllamaClient()
        response = await client.generate("What is gradient descent?")
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model
        self._timeout = settings.ollama_timeout
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def generate(self, prompt: str, system: str | None = None) -> str:
        """
        Send a prompt to Ollama and return the response text.
        Raises httpx.HTTPError on connection failure.
        """
        payload: dict = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 512,
            },
        }
        if system:
            payload["system"] = system

        logger.debug("ollama_request", model=self._model, prompt_len=len(prompt))

        response = await self._client.post(
            f"{self._base_url}/api/generate",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("response", "").strip()

        logger.debug(
            "ollama_response",
            model=self._model,
            response_len=len(text),
            eval_duration_ms=round(data.get("eval_duration", 0) / 1e6, 1),
        )
        return text

    async def list_models(self) -> list[str]:
        """Return names of models currently pulled in Ollama."""
        resp = await self._client.get(f"{self._base_url}/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]

    async def is_healthy(self) -> bool:
        try:
            resp = await self._client.get(f"{self._base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
