from pydantic import BaseModel, Field
from uuid import UUID
from typing import Literal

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

class ExtractedClaim(BaseModel):

    claim: str = Field(
        min_length=15,
        max_length=2000,
    )

    category: Literal[
        "fact",
        "statistic",
        "opinion",
        "prediction",
        "definition",
    ]

    evidence_quote: str = Field(
        min_length=10,
        max_length=3000,
    )

    evidence_type: Literal[
        "direct_quote",
        "statistic",
        "paraphrase",
    ]

    confidence: float = Field(
        ge=0,
        le=1,
    )

    importance: int = Field(
        default=3,
        ge=1,
        le=5,
    )


class EvidenceExtraction(BaseModel):
    claims: list[ExtractedClaim] = Field(
        default_factory=list,
        max_length=30,
    )

class ResearchClaimResponse(BaseModel):
    id: UUID
    research_job_id: UUID
    source_id: UUID
    claim: str
    category: str
    confidence: float
    importance: int

class ResearchEvidenceResponse(BaseModel):
    id: UUID
    claim_id: UUID
    quote: str
    evidence_type: str

class ResearchEvidenceResult(BaseModel):
    job_id: UUID
    total_sources_analyzed: int
    total_claims_extracted: int
    total_claims_saved: int
    claims: list[dict]

class ClaimGroupItem(BaseModel):
    canonical_claim: str = Field(
        min_length=15,
        max_length=2000,
    )
    claim_ids: list[UUID] = Field(
        min_length=2,
        max_length=100,
    )

class ClaimGroupingExtraction(BaseModel):

    groups: list[ClaimGroupItem] = Field(
        default_factory=list,
        max_length=100,
    )


class FactCheckItem(BaseModel):
    group_id: UUID
    verdict: Literal[
        "supported",
        "contradicted",
        "insufficient_evidence",
    ]
    explanation: str = Field(
        min_length=10,
        max_length=3000,
    )
    confidence: float = Field(
        ge=0,
        le=1,
    )
    supporting_source_ids: list[UUID] = Field(
        default_factory=list,
        max_length=100,
    )
    contradicting_source_ids: list[UUID] = Field(
        default_factory=list,
        max_length=100,
    )
    missing_information: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

class FactCheckExtraction(BaseModel):

    checks: list[FactCheckItem] = Field(
        default_factory=list,
        max_length=100,
    )

class ResearchFactCheckResult(BaseModel):
    job_id: UUID
    total_claim_groups: int
    supported_claims: int
    contradicted_claims: int
    insufficient_evidence_claims: int
    fact_checks: list[dict]

class QualityEvaluationExtraction(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    source_coverage_score: int = Field(ge=0, le=100)
    evidence_sufficiency_score: int = Field(ge=0, le=100)
    question_coverage_score: int = Field(ge=0, le=100)
    unresolved_contradictions: int = Field(ge=0)
    decision: Literal[
        "ready_for_report",
        "needs_more_research",
    ]
    summary: str = Field(
        min_length=20,
        max_length=3000,
    )
    unanswered_questions: list[str] = Field(
        default_factory=list,
        max_length=30,
    )
    research_gaps: list[str] = Field(
        default_factory=list,
        max_length=30,
    )
    recommended_queries: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

class ResearchQualityResult(BaseModel):
    job_id: UUID
    iteration: int
    overall_score: int
    source_coverage_score: int
    evidence_sufficiency_score: int
    question_coverage_score: int
    unresolved_contradictions: int
    decision: Literal[
        "ready_for_report",
        "needs_more_research",
    ]
    summary: str
    unanswered_questions: list[str]
    research_gaps: list[str]
    recommended_queries: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

class ResearchIterationResult(BaseModel):
    job_id: UUID

    initial_decision: Literal[
        "ready_for_report",
        "needs_more_research",
    ]

    final_decision: Literal[
        "ready_for_report",
        "needs_more_research",
    ]

    iterations_completed: int
    max_additional_iterations: int

    stopped_reason: str

    quality_evaluations: list[dict] = Field(default_factory=list)

    token_usage_by_stage: dict[str, dict[str, int]] = Field(default_factory=dict)

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0