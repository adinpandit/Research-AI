from pydantic import BaseModel, Field
from uuid import UUID

class ResearchBrief(BaseModel):
    title: str
    executive_summary: str
    research_objectives: list[str]
    key_questions: list[str]
    scope_inclusions: list[str]
    scope_exclusions: list[str]
    suggested_search_queries: list[str]

class ResearchBriefRequest(BaseModel):
    query: str = Field(
        min_length=10,
        max_length=5000,
    )
    depth: int = Field(
        default=2,
        ge=1,
        le=5,
    )

class ResearchBriefResult(BaseModel):
    brief: ResearchBrief
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

class ResearchSearchRequest(BaseModel):
    query: str = Field(
        min_length=10,
        max_length=5000,
    )
    depth: int = Field(
        default=2,
        ge=1,
        le=5,
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
    )

class SearchSource(BaseModel):
    query: str
    title: str
    url: str
    content: str
    score: float | None = None
    published_date: str | None = None
    favicon: str | None = None

class ResearchSearchResult(BaseModel):
    brief: ResearchBrief
    model: str
    search_queries: list[str]
    sources: list[SearchSource]
    total_sources: int

class SourceExtractionRequest(BaseModel):
    query: str = Field(
        min_length=10,
        max_length=5000,
    )
    depth: int = Field(
        default=2,
        ge=1,
        le=5,
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
    )
    max_sources: int = Field(
        default=10,
        ge=1,
        le=20,
    )
    extract_depth: str = Field(
        default="basic",
        pattern="^(basic|advanced)$",
    )

class ProcessedSource(BaseModel):
    query: str
    title: str
    url: str
    content: str
    score: float | None = None
    published_date: str | None = None
    favicon: str | None = None
    word_count: int
    character_count: int
    extraction_status: str
    extraction_error: str | None = None

class ResearchSourcesResult(BaseModel):
    brief: ResearchBrief
    model: str
    search_queries: list[str]
    sources: list[ProcessedSource]
    total_sources: int
    successful_extractions: int
    failed_extractions: int

class ResearchJobCreateRequest(BaseModel):
    user_id: UUID
    query: str = Field(
        min_length=10,
        max_length=5000,
    )
    depth: int = Field(
        default=2,
        ge=1,
        le=5,
    )
    max_sources: int = Field(
        default=10,
        ge=1,
        le=20,
    )

class ResearchJobResponse(BaseModel):
    id: UUID
    user_id: UUID
    query: str
    status: str
    depth: int
    max_sources: int

class PersistedResearchSourcesResult(BaseModel):
    job_id: UUID
    brief: ResearchBrief
    model: str
    search_queries: list[str]
    sources: list[ProcessedSource]
    total_sources: int
    successful_extractions: int
    failed_extractions: int