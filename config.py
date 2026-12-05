import os
import logging
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("health_info")

load_dotenv(override=True)


class LocalChromaEmbeddings(Embeddings):
    """Локальні ONNX-ембединги ChromaDB (all-MiniLM-L6-v2), не потребують API-ключа."""

    def __init__(self) -> None:
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vec)) for vec in self._ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self._ef([text])[0]))


def get_llm(
    model_name: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Повертає LLM через OpenRouter (підтримує будь-яку модель з каталогу OpenRouter)."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    assert api_key, "Встановіть OPENROUTER_API_KEY у файлі .env"

    model = model_name or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=4096,
        timeout=45,
        default_headers={
            "HTTP-Referer": "https://localhost/health-info-agent",
            "X-Title": "Health Info Agent",
        },
    )


def get_benchmark_models() -> list[str]:
    """Повертає список моделей з .env для порівняльного тестування."""
    raw = os.getenv(
        "BENCHMARK_MODELS",
        "openai/gpt-4o-mini,google/gemini-3.8-flash,anthropic/claude-haiku-4.5",
    )
    return [m.strip() for m in raw.split(",") if m.strip()]


def get_embeddings() -> Embeddings:
    return LocalChromaEmbeddings()


if __name__ == "__main__":
    llm = get_llm()
    resp = llm.invoke("Відповідай одним реченням: чи працює з'єднання з OpenRouter?")
    print(f"✅ Середовище готове. Модель: {llm.model_name}")
    print(f"Відповідь: {resp.content}")