from pydantic import BaseModel, Field

class ResearchBrief(BaseModel):

    title: str = Field(
        description="A concise title for the research topic."
    )

    executive_summary: str = Field(
        description="A short overview of the research topic."
    )

    research_objectives: list[str] = Field(
        description="The main objectives of the research."
    )

    key_questions: list[str] = Field(
        description="Important questions the research should answer."
    )

    scope_inclusions: list[str] = Field(
        description="Topics and dimensions that should be covered."
    )

    scope_exclusions: list[str] = Field(
        description="Topics that should be excluded from this research."
    )

    suggested_search_queries: list[str] = Field(
        description="Search queries that can be used to find relevant evidence."
    )


class ResearchBriefRequest(BaseModel):

    query: str = Field(
        min_length=10,
        max_length=5000
    )

    depth: int = Field(
        default=2,
        ge=1,
        le=5
    )


class ResearchBriefResult(BaseModel):

    brief: ResearchBrief

    model: str

    input_tokens: int | None = None

    output_tokens: int | None = None

    total_tokens: int | None = None
