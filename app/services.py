from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from sqlalchemy import Select, and_, desc, or_, select
from sqlalchemy.orm import Session

from app import models
from app.config import Settings
from app.providers import EmbeddingProvider, LLMProvider, TTSProvider, news_provider_for
from app.utils import (
    cosine_similarity,
    extract_entities,
    join_csv,
    normalize_url,
    split_csv,
    vector_from_json,
    vector_to_json,
)


POSITIVE = {"growth", "profit", "record", "beat", "surge", "gain", "approval", "partnership"}
NEGATIVE = {"loss", "decline", "risk", "probe", "lawsuit", "fall", "cut", "warning", "recall"}


def seed_from_yaml(session: Session, settings: Settings) -> None:
    if not settings.source_config_path.exists():
        return
    data = yaml.safe_load(settings.source_config_path.read_text(encoding="utf-8")) or {}
    for source_data in data.get("sources", []):
        existing = session.scalar(select(models.Source).where(models.Source.name == source_data["name"]))
        if existing:
            continue
        session.add(
            models.Source(
                name=source_data["name"],
                kind=source_data.get("kind", "rss"),
                url=source_data["url"],
                sectors=join_csv(source_data.get("sectors", [])),
                enabled=True,
            )
        )
    session.commit()


def upsert_source(session: Session, payload) -> models.Source:
    source = session.scalar(select(models.Source).where(models.Source.name == payload.name))
    if source is None:
        source = models.Source(name=payload.name)
        session.add(source)
    source.kind = payload.kind
    source.url = payload.url
    source.sectors = join_csv(payload.sectors)
    source.enabled = payload.enabled
    session.commit()
    session.refresh(source)
    return source


async def ingest_sources(session: Session, settings: Settings) -> int:
    count = 0
    sources = session.scalars(select(models.Source).where(models.Source.enabled.is_(True))).all()
    for source in sources:
        provider = news_provider_for(source.kind, settings)
        for raw in await provider.fetch(source):
            canonical_url = normalize_url(raw.url)
            existing = session.scalar(
                select(models.Article).where(models.Article.canonical_url == canonical_url)
            )
            if existing:
                continue
            text = f"{raw.title}. {raw.content}"
            article = models.Article(
                source_id=source.id,
                title=raw.title,
                canonical_url=canonical_url,
                published_at=raw.published_at,
                author=raw.author,
                content=raw.content,
                sector=raw.sector,
                entities=join_csv(extract_entities(text)),
            )
            session.add(article)
            count += 1
    session.commit()
    return count


def analyze_article(article: models.Article) -> dict:
    text = f"{article.title} {article.content}".lower()
    positive_hits = sum(1 for word in POSITIVE if word in text)
    negative_hits = sum(1 for word in NEGATIVE if word in text)
    raw_score = positive_hits - negative_hits
    sentiment = "neutral"
    if raw_score > 0:
        sentiment = "positive"
    elif raw_score < 0:
        sentiment = "negative"
    score = max(-1.0, min(1.0, raw_score / 4))
    confidence = min(0.95, 0.55 + 0.1 * abs(raw_score))
    summary_source = article.content or article.title
    summary = summary_source[:280].strip()
    if len(summary_source) > 280:
        summary += "..."
    impact = (
        f"For {article.sector} analysts, this may affect market expectations, competitor "
        f"positioning, customer demand, or regulatory attention. Verify against the cited source."
    )
    rationale = f"Detected {positive_hits} positive and {negative_hits} negative market terms."
    return {
        "summary": summary,
        "impact_analysis": impact,
        "sentiment": sentiment,
        "sentiment_score": score,
        "confidence": confidence,
        "rationale": rationale,
    }


def process_articles(session: Session, embedding_provider: EmbeddingProvider) -> int:
    articles = session.scalars(select(models.Article)).all()
    processed = 0
    for article in articles:
        if article.embedding is None:
            vector = embedding_provider.embed(f"{article.title}\n{article.content}")
            article.embedding = models.ArticleEmbedding(vector_json=vector_to_json(vector))
        if article.analysis is None:
            article.analysis = models.ArticleAnalysis(**analyze_article(article))
        processed += 1
    session.commit()
    return processed


def article_to_dict(article: models.Article) -> dict:
    return {
        "id": article.id,
        "source_id": article.source_id,
        "source_name": article.source.name,
        "title": article.title,
        "canonical_url": article.canonical_url,
        "published_at": article.published_at,
        "author": article.author,
        "content": article.content,
        "sector": article.sector,
        "entities": split_csv(article.entities),
        "analysis": article.analysis,
    }


def filtered_articles(
    session: Session,
    sector: str | None = None,
    company: str | None = None,
    source_id: int | None = None,
    sentiment: str | None = None,
    since: datetime | None = None,
    limit: int = 50,
) -> list[models.Article]:
    stmt: Select = select(models.Article).join(models.Source).outerjoin(models.ArticleAnalysis)
    conditions = []
    if sector:
        conditions.append(models.Article.sector == sector)
    if company:
        like = f"%{company}%"
        conditions.append(or_(models.Article.title.ilike(like), models.Article.entities.ilike(like)))
    if source_id:
        conditions.append(models.Article.source_id == source_id)
    if sentiment:
        conditions.append(models.ArticleAnalysis.sentiment == sentiment)
    if conditions:
        stmt = stmt.where(and_(*conditions))
    stmt = stmt.order_by(desc(models.Article.published_at), desc(models.Article.created_at)).limit(limit)
    articles = list(session.scalars(stmt).unique().all())
    if since:
        since_naive = since.replace(tzinfo=None)
        articles = [
            article
            for article in articles
            if article.published_at
            and article.published_at.replace(tzinfo=None) >= since_naive
        ]
    return articles


def rag_query(
    session: Session,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    question: str,
    sector: str | None,
    companies: list[str],
    days: int,
    limit: int,
) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    candidates = filtered_articles(session, sector=sector, since=since, limit=200)
    if companies:
        lowered = [company.lower() for company in companies]
        candidates = [
            article
            for article in candidates
            if any(company in f"{article.title} {article.entities}".lower() for company in lowered)
        ]
    query_vector = embedding_provider.embed(question)
    scored = []
    for article in candidates:
        if article.embedding and article.analysis:
            scored.append((cosine_similarity(query_vector, vector_from_json(article.embedding.vector_json)), article))
    ranked = [article for _, article in sorted(scored, key=lambda item: item[0], reverse=True)[:limit]]
    context = [
        {
            "title": article.title,
            "summary": article.analysis.summary,
            "impact": article.analysis.impact_analysis,
            "url": article.canonical_url,
        }
        for article in ranked
    ]
    return {
        "answer": llm_provider.generate(question, context),
        "citations": [
            {"article_id": article.id, "title": article.title, "url": article.canonical_url}
            for article in ranked
        ],
    }


def create_watchlist(session: Session, payload) -> models.Watchlist:
    watchlist = models.Watchlist(
        name=payload.name,
        sectors=join_csv(payload.sectors),
        companies=join_csv(payload.companies),
        competitors=join_csv(payload.competitors),
    )
    session.add(watchlist)
    session.commit()
    session.refresh(watchlist)
    return watchlist


def watchlist_feed(session: Session, watchlist: models.Watchlist) -> list[models.Article]:
    sectors = split_csv(watchlist.sectors)
    companies = split_csv(watchlist.companies) + split_csv(watchlist.competitors)
    articles = filtered_articles(session, limit=200)
    result = []
    for article in articles:
        sector_match = not sectors or article.sector in sectors
        text = f"{article.title} {article.entities}".lower()
        company_match = not companies or any(company.lower() in text for company in companies)
        if sector_match and company_match:
            result.append(article)
    return result[:50]


def generate_daily_briefing(session: Session, tts_provider: TTSProvider, storage_dir: Path) -> models.Briefing:
    since = datetime.now(timezone.utc) - timedelta(days=1)
    articles = [article for article in filtered_articles(session, since=since, limit=10) if article.analysis]
    lines = ["Daily AI News Briefing", ""]
    for index, article in enumerate(articles, start=1):
        lines.append(f"{index}. {article.title}")
        lines.append(article.analysis.summary)
        lines.append(f"Sentiment: {article.analysis.sentiment} ({article.analysis.confidence:.0%} confidence)")
        lines.append(f"Source: {article.canonical_url}")
        lines.append("")
    if not articles:
        lines.append("No new analyzed articles were found in the last 24 hours.")
    transcript = "\n".join(lines).strip()
    briefing = models.Briefing(
        title=f"Daily Briefing {datetime.now(timezone.utc).date().isoformat()}",
        transcript=transcript,
        article_count=len(articles),
    )
    session.add(briefing)
    session.commit()
    session.refresh(briefing)
    audio_path = storage_dir / f"briefing-{briefing.id}.txt"
    tts_provider.synthesize(transcript, audio_path)
    briefing.audio_path = str(audio_path)
    session.commit()
    session.refresh(briefing)
    return briefing
