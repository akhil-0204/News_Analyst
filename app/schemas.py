from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceCreate(BaseModel):
    name: str
    kind: str = "rss"
    url: str
    sectors: list[str] = Field(default_factory=list)
    enabled: bool = True


class SourceRead(SourceCreate):
    id: int
    model_config = ConfigDict(from_attributes=True)

    @field_validator("sectors", mode="before")
    @classmethod
    def parse_sectors(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


class AnalysisRead(BaseModel):
    summary: str
    impact_analysis: str
    sentiment: str
    sentiment_score: float
    confidence: float
    rationale: str
    model_config = ConfigDict(from_attributes=True)


class ArticleRead(BaseModel):
    id: int
    source_id: int
    source_name: str
    title: str
    canonical_url: str
    published_at: datetime | None
    author: str | None
    content: str
    sector: str
    entities: list[str]
    analysis: AnalysisRead | None = None


class WatchlistCreate(BaseModel):
    name: str
    sectors: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)


class WatchlistRead(WatchlistCreate):
    id: int


class QueryRequest(BaseModel):
    question: str
    sector: str | None = None
    companies: list[str] = Field(default_factory=list)
    days: int = 14
    limit: int = 5


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]


class BriefingRead(BaseModel):
    id: int
    title: str
    transcript: str
    audio_path: str | None
    created_at: datetime
    article_count: int
    model_config = ConfigDict(from_attributes=True)
