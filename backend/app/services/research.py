from app.services.llm import OpenAIService
from app.schemas.research import ResearchBriefResult

class ResearchService:

    def __init__(self, llm_service: OpenAIService):

        self.llm_service = llm_service

    async def create_research_brief(
        self,
        query: str,
        depth: int
    ) -> ResearchBriefResult:

        brief, usage = await (
            self.llm_service.generate_research_brief(
                query=query,
                depth=depth
            )
        )

        return ResearchBriefResult(
            brief=brief,
            model=self.llm_service.model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            total_tokens=usage["total_tokens"]
        )
