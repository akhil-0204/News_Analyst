from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import feedparser
import httpx

from app.config import Settings
from app.utils import clean_text, normalize_url, parse_datetime, stable_embedding


@dataclass
class RawArticle:
    source_name: str
    title: str
    url: str
    published_at: object | None
    author: str | None
    content: str
    sector: str


class NewsProvider:
    async def fetch(self, source: object) -> list[RawArticle]:
        raise NotImplementedError


class RssNewsProvider(NewsProvider):
    async def fetch(self, source: object) -> list[RawArticle]:
        parsed = feedparser.parse(source.url)
        articles: list[RawArticle] = []
        sectors = [item.strip() for item in source.sectors.split(",") if item.strip()] or ["general"]
        for entry in parsed.entries[:30]:
            content = clean_text(
                getattr(entry, "summary", "")
                or " ".join(item.value for item in getattr(entry, "content", []) if hasattr(item, "value"))
            )
            articles.append(
                RawArticle(
                    source_name=source.name,
                    title=clean_text(getattr(entry, "title", "Untitled")),
                    url=normalize_url(getattr(entry, "link", "")),
                    published_at=parse_datetime(getattr(entry, "published", None)),
                    author=getattr(entry, "author", None),
                    content=content,
                    sector=sectors[0],
                )
            )
        return [article for article in articles if article.title and article.url]


class NewsApiProvider(NewsProvider):
    def __init__(self, api_key: str | None):
        self.api_key = api_key

    async def fetch(self, source: object) -> list[RawArticle]:
        if not self.api_key:
            return []
        separator = "&" if "?" in source.url else "?"
        url = f"{source.url}{separator}apiKey={self.api_key}"
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(url)
            response.raise_for_status()
        payload = response.json()
        sectors = [item.strip() for item in source.sectors.split(",") if item.strip()] or ["general"]
        articles = []
        for item in payload.get("articles", [])[:30]:
            articles.append(
                RawArticle(
                    source_name=source.name,
                    title=clean_text(item.get("title") or "Untitled"),
                    url=normalize_url(item.get("url") or ""),
                    published_at=parse_datetime(item.get("publishedAt")),
                    author=item.get("author"),
                    content=clean_text(" ".join([item.get("description") or "", item.get("content") or ""])),
                    sector=sectors[0],
                )
            )
        return [article for article in articles if article.title and article.url]


class EmbeddingProvider:
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimensions: int):
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        return stable_embedding(text, self.dimensions)


class LLMProvider:
    def generate(self, prompt: str, context: list[dict]) -> str:
        raise NotImplementedError


class LocalLLMProvider(LLMProvider):
    def generate(self, prompt: str, context: list[dict]) -> str:
        if not context:
            return "No relevant cited sources were found for this request."
        lines = [f"Analyst answer for: {prompt}", ""]
        for index, item in enumerate(context, start=1):
            lines.append(f"[{index}] {item['title']}: {item['summary']}")
            lines.append(f"Impact: {item['impact']}")
            lines.append(f"Source: {item['url']}")
        return "\n".join(lines)


class TTSProvider:
    def synthesize(self, text: str, output_path: Path) -> Path:
        raise NotImplementedError


class LocalTTSProvider(TTSProvider):
    def synthesize(self, text: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(f"Local audio placeholder\n\n{text}".encode("utf-8"))
        return output_path


def news_provider_for(kind: str, settings: Settings) -> NewsProvider:
    if kind == "newsapi":
        return NewsApiProvider(settings.news_api_key)
    return RssNewsProvider()
