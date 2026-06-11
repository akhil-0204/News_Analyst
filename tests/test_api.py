from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app import models, services
from app.database import get_db
from app.dependencies import get_embedding_provider
from app.main import app
from app.providers import LocalEmbeddingProvider


def test_article_and_query_api(session):
    source = models.Source(name="API Feed", kind="rss", url="https://example.com", sectors="technology")
    session.add(source)
    session.commit()
    article = models.Article(
        source_id=source.id,
        title="Contoso faces regulatory warning",
        canonical_url="https://example.com/contoso",
        published_at=datetime.now(timezone.utc),
        content="Contoso received a regulatory warning that may cut demand.",
        sector="technology",
        entities="Contoso",
    )
    session.add(article)
    session.commit()
    services.process_articles(session, LocalEmbeddingProvider(32))

    def override_db():
        yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedding_provider] = lambda: LocalEmbeddingProvider(32)
    try:
        with TestClient(app) as client:
            articles_response = client.get("/articles?sector=technology&company=Contoso")
            assert articles_response.status_code == 200
            articles = articles_response.json()
            assert articles[0]["analysis"]["sentiment"] == "negative"

            query_response = client.post(
                "/analysis/query",
                json={"question": "What happened to Contoso?", "sector": "technology", "companies": ["Contoso"]},
            )
            assert query_response.status_code == 200
            assert query_response.json()["citations"][0]["title"] == "Contoso faces regulatory warning"
    finally:
        app.dependency_overrides.clear()


def test_dashboard_renders(session):
    def override_db():
        yield session

    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            response = client.get("/")
            assert response.status_code == 200
            assert "Analyst Intelligence Feed" in response.text
    finally:
        app.dependency_overrides.clear()
