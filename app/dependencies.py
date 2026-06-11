from functools import lru_cache

from app.config import get_settings
from app.providers import LocalEmbeddingProvider, LocalLLMProvider, LocalTTSProvider


@lru_cache
def get_embedding_provider() -> LocalEmbeddingProvider:
    return LocalEmbeddingProvider(get_settings().embedding_dimensions)


@lru_cache
def get_llm_provider() -> LocalLLMProvider:
    return LocalLLMProvider()


@lru_cache
def get_tts_provider() -> LocalTTSProvider:
    return LocalTTSProvider()
