from datetime import datetime, timezone

import pytest

from app import models, services
from app.config import Settings
from app.providers import LocalEmbeddingProvider, LocalLLMProvider, LocalTTSProvider, RawArticle


class FakeNewsProvider:
    async def fetch(self, source):
        return [
            RawArticle(
                source_name=source.name,
                title="Acme reports record growth",
                url="https://example.com/acme?utm_source=test",
                published_at=datetime.now(timezone.utc),
                author="Analyst Desk",
                content="Acme beat expectations with record profit growth across cloud products.",
                sector="technology",
            ),
            RawArticle(
                source_name=source.name,
                title="Acme duplicate",
                url="https://example.com/acme",
                published_at=datetime.now(timezone.utc),
                author=None,
                content="Duplicate should not be inserted.",
                sector="technology",
            ),
        ]


@pytest.mark.asyncio
async def test_ingest_deduplicates_and_processes_articles(monkeypatch, session):
    source = models.Source(
        name="Example Feed",
        kind="rss",
        url="https://example.com/rss",
        sectors="technology",
        enabled=True,
    )
    session.add(source)
    session.commit()
    monkeypatch.setattr(services, "news_provider_for", lambda kind, settings: FakeNewsProvider())

    ingested = await services.ingest_sources(session, Settings())
    processed = services.process_articles(session, LocalEmbeddingProvider(32))

    articles = session.query(models.Article).all()
    assert ingested == 1
    assert processed == 1
    assert len(articles) == 1
    assert articles[0].analysis.sentiment == "positive"
    assert articles[0].embedding is not None


def test_rag_query_returns_citations(session):
    source = models.Source(name="Example", kind="rss", url="https://example.com", sectors="technology")
    session.add(source)
    session.commit()
    article = models.Article(
        source_id=source.id,
        title="Acme cloud growth accelerates",
        canonical_url="https://example.com/acme-cloud",
        published_at=datetime.now(timezone.utc),
        content="Acme cloud revenue showed record growth.",
        sector="technology",
        entities="Acme",
    )
    session.add(article)
    session.commit()
    services.process_articles(session, LocalEmbeddingProvider(32))

    response = services.rag_query(
        session,
        LocalEmbeddingProvider(32),
        LocalLLMProvider(),
        "What is happening with Acme cloud?",
        "technology",
        ["Acme"],
        30,
        3,
    )

    assert "Acme cloud growth accelerates" in response["answer"]
    assert response["citations"][0]["url"] == "https://example.com/acme-cloud"


def test_generate_daily_briefing_persists_transcript_and_audio(tmp_path, session):
    source = models.Source(name="Example", kind="rss", url="https://example.com", sectors="finance")
    session.add(source)
    session.commit()
    article = models.Article(
        source_id=source.id,
        title="Bank shares gain",
        canonical_url="https://example.com/bank",
        published_at=datetime.now(timezone.utc),
        content="Bank shares gain after profit beat.",
        sector="finance",
        entities="Bank",
    )
    session.add(article)
    session.commit()
    services.process_articles(session, LocalEmbeddingProvider(32))

    briefing = services.generate_daily_briefing(session, LocalTTSProvider(), tmp_path)

    assert briefing.article_count == 1
    assert "Bank shares gain" in briefing.transcript
    assert briefing.audio_path is not None
    assert tmp_path.joinpath(f"briefing-{briefing.id}.txt").exists()
