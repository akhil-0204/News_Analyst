from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app import models, schemas, services
from app.config import get_settings
from app.database import SessionLocal, get_db, init_db
from app.dependencies import get_embedding_provider, get_llm_provider, get_tts_provider
from app.providers import EmbeddingProvider, LLMProvider, TTSProvider
from app.utils import split_csv

settings = get_settings()
app = FastAPI(title=settings.app_name)
templates = Jinja2Templates(directory="app/templates")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
scheduler = BackgroundScheduler()


def run_ingestion_job() -> None:
    with SessionLocal() as session:
        asyncio.run(services.ingest_sources(session, settings))
        services.process_articles(session, get_embedding_provider())


def run_briefing_job() -> None:
    with SessionLocal() as session:
        services.generate_daily_briefing(
            session, get_tts_provider(), settings.briefing_storage_dir
        )


@app.on_event("startup")
def startup() -> None:
    init_db()
    settings.briefing_storage_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as session:
        services.seed_from_yaml(session, settings)
    if settings.enable_scheduler and not scheduler.running:
        scheduler.add_job(
            run_ingestion_job,
            "interval",
            minutes=settings.ingest_interval_minutes,
            id="news-ingestion",
            replace_existing=True,
        )
        scheduler.add_job(
            run_briefing_job,
            "cron",
            hour=settings.daily_briefing_hour,
            id="daily-briefing",
            replace_existing=True,
        )
        scheduler.start()


@app.on_event("shutdown")
def shutdown() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    articles = services.filtered_articles(db, limit=25)
    briefing = db.scalar(select(models.Briefing).order_by(desc(models.Briefing.created_at)).limit(1))
    sources = db.scalars(select(models.Source).order_by(models.Source.name)).all()
    watchlists = db.scalars(select(models.Watchlist).order_by(models.Watchlist.name)).all()
    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    for article in articles:
        if article.analysis:
            sentiment_counts[article.analysis.sentiment] = sentiment_counts.get(article.analysis.sentiment, 0) + 1
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "request": request,
            "articles": articles,
            "briefing": briefing,
            "sources": sources,
            "watchlists": watchlists,
            "sentiment_counts": sentiment_counts,
        },
    )


@app.post("/admin/ingest")
async def trigger_ingest(
    db: Session = Depends(get_db),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
) -> dict:
    ingested = await services.ingest_sources(db, settings)
    processed = services.process_articles(db, embedding_provider)
    return {"ingested": ingested, "processed": processed}


@app.post("/admin/briefings", response_model=schemas.BriefingRead)
def trigger_briefing(
    db: Session = Depends(get_db),
    tts_provider: TTSProvider = Depends(get_tts_provider),
) -> models.Briefing:
    return services.generate_daily_briefing(db, tts_provider, settings.briefing_storage_dir)


@app.post("/sources", response_model=schemas.SourceRead)
def create_source(payload: schemas.SourceCreate, db: Session = Depends(get_db)) -> models.Source:
    return services.upsert_source(db, payload)


@app.get("/sources", response_model=list[schemas.SourceRead])
def list_sources(db: Session = Depends(get_db)) -> list[models.Source]:
    return list(db.scalars(select(models.Source).order_by(models.Source.name)).all())


@app.get("/articles", response_model=list[schemas.ArticleRead])
def list_articles(
    sector: str | None = None,
    company: str | None = None,
    source_id: int | None = None,
    sentiment: str | None = None,
    days: int | None = Query(default=None, ge=1, le=365),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    return [
        services.article_to_dict(article)
        for article in services.filtered_articles(
            db, sector=sector, company=company, source_id=source_id, sentiment=sentiment, since=since, limit=limit
        )
    ]


@app.get("/articles/{article_id}", response_model=schemas.ArticleRead)
def get_article(article_id: int, db: Session = Depends(get_db)) -> dict:
    article = db.get(models.Article, article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return services.article_to_dict(article)


@app.post("/watchlists", response_model=schemas.WatchlistRead)
def create_watchlist(payload: schemas.WatchlistCreate, db: Session = Depends(get_db)) -> dict:
    watchlist = services.create_watchlist(db, payload)
    return {
        "id": watchlist.id,
        "name": watchlist.name,
        "sectors": split_csv(watchlist.sectors),
        "companies": split_csv(watchlist.companies),
        "competitors": split_csv(watchlist.competitors),
    }


@app.get("/watchlists/{watchlist_id}/feed", response_model=list[schemas.ArticleRead])
def get_watchlist_feed(watchlist_id: int, db: Session = Depends(get_db)) -> list[dict]:
    watchlist = db.get(models.Watchlist, watchlist_id)
    if watchlist is None:
        raise HTTPException(status_code=404, detail="Watchlist not found")
    return [services.article_to_dict(article) for article in services.watchlist_feed(db, watchlist)]


@app.post("/analysis/query", response_model=schemas.QueryResponse)
def analysis_query(
    payload: schemas.QueryRequest,
    db: Session = Depends(get_db),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    llm_provider: LLMProvider = Depends(get_llm_provider),
) -> dict:
    return services.rag_query(
        db,
        embedding_provider,
        llm_provider,
        payload.question,
        payload.sector,
        payload.companies,
        payload.days,
        payload.limit,
    )


@app.get("/briefings/daily", response_model=schemas.BriefingRead)
def latest_daily_briefing(db: Session = Depends(get_db)) -> models.Briefing:
    briefing = db.scalar(select(models.Briefing).order_by(desc(models.Briefing.created_at)).limit(1))
    if briefing is None:
        raise HTTPException(status_code=404, detail="No briefing has been generated")
    return briefing


@app.get("/briefings/{briefing_id}/audio")
def briefing_audio(briefing_id: int, db: Session = Depends(get_db)) -> FileResponse:
    briefing = db.get(models.Briefing, briefing_id)
    if briefing is None or not briefing.audio_path:
        raise HTTPException(status_code=404, detail="Briefing audio not found")
    path = Path(briefing.audio_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Briefing audio file missing")
    return FileResponse(path, media_type="audio/mpeg", filename=path.name)
