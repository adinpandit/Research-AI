import asyncio

from urllib.parse import urlsplit, urlunsplit
from app.services.llm import OpenAIService
from app.services.source_processing import process_extracted_content
from app.services.tavily import TavilyService, TavilyError

from app.schemas.research import (
    ResearchBriefResult,
    ResearchSearchResult,
    ResearchSourcesResult,
    SearchSource,
    ProcessedSource,
)

class ResearchService:

    def __init__(
        self,
        llm_service: OpenAIService,
        tavily_service: TavilyService | None=None,
    ):

        self.llm_service = llm_service
        self.tavily_service = tavily_service

    @staticmethod
    def normalize_url(url: str) -> str:
        try:
            parsed = urlsplit(url.strip())

            if parsed.scheme not in {"http", "https"}:
                return ""

            if not parsed.netloc:
                return ""

            return urlunsplit((
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path.rstrip("/"),
                parsed.query,
                "",
            ))

        except ValueError:

            return ""

    async def create_research_brief(
        self,
        query: str,
        depth: int,
    ) -> ResearchBriefResult:

        result = await self.llm_service.generate_research_brief(
            query=query,
            depth=depth,
        )

        return ResearchBriefResult(
            brief=result["brief"],
            model=self.llm_service.model,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            total_tokens=result["total_tokens"],
        )

    async def collect_search_results(
        self,
        search_queries: list[str],
        max_results: int,
    ) -> list[dict]:

        if self.tavily_service is None:

            raise TavilyError(
                "Tavily service is not configured."
            )

        responses = await asyncio.gather(
            *[
                self.tavily_service.search(
                    query=search_query,
                    max_results=max_results,
                )
                for search_query in search_queries
            ]
        )

        candidates = {}

        for search_query, results in zip(
            search_queries,
            responses,
        ):

            for item in results:

                original_url = item.get("url", "")

                normalized_url = self.normalize_url(
                    original_url
                )

                if not normalized_url:
                    continue

                candidate = {
                    "query": search_query,
                    "title": item.get("title", ""),
                    "url": original_url,
                    "content": item.get("content", ""),
                    "score": item.get("score"),
                    "published_date": item.get("published_date"),
                    "favicon": item.get("favicon"),
                }

                existing = candidates.get(normalized_url)

                if existing is None:

                    candidates[normalized_url] = candidate

                elif (
                    candidate["score"] is not None
                    and (
                        existing["score"] is None
                        or candidate["score"] > existing["score"]
                    )
                ):

                    candidates[normalized_url] = candidate

        return sorted(
            candidates.values(),
            key=lambda item: (
                item["score"]
                if item["score"] is not None
                else -1
            ),
            reverse=True,
        )
    
    async def search_research(
        self,
        query: str,
        depth: int,
        max_results: int,
    ) -> ResearchSearchResult:

        if self.tavily_service is None:
            raise TavilyError("Tavily service is not configured.")
        
        brief_result = await self.create_research_brief(
            query=query,
            depth=depth,
        )

        search_queries = brief_result.brief.suggested_search_queries[:5]

        if not search_queries:
            raise ValueError(
                "No search queries were generated."
            )

        search_responses = await asyncio.gather(
            *[
                self.tavily_service.search(
                    query=search_query,
                    max_results=max_results,
                )
                for search_query in search_queries
            ]
        )

        sources = []

        seen_urls = set()

        for search_query, results in zip(
            search_queries,
            search_responses,
        ):

            for item in results:

                url = item.get("url", "")

                if not url or url in seen_urls:
                    continue

                seen_urls.add(url)

                sources.append(
                    SearchSource(
                        query=search_query,
                        title=item.get("title", ""),
                        url=url,
                        content=item.get("content", ""),
                        raw_content=item.get("raw_content"),
                        score=item.get("score"),
                        published_date=item.get("published_date"),
                    )
                )

        return ResearchSearchResult(
            brief=brief_result.brief,
            model=brief_result.model,
            search_queries=search_queries,
            sources=sources,
            total_sources=len(sources),
        )

    async def extract_research_sources(
        self,
        query: str,
        depth: int,
        max_results: int,
        max_sources: int,
        extract_depth: str,
    ) -> ResearchSourcesResult:

        if self.tavily_service is None:
            raise TavilyError("Tavily service is not configured.")

        brief_result = await self.create_research_brief(
            query=query,
            depth=depth,
        )

        search_queries = brief_result.brief.suggested_search_queries[:5]

        if not search_queries:
            raise ValueError(
                "No search queries were generated."
            )

        candidates = await self.collect_search_results(
            search_queries=search_queries,
            max_results=max_results,
        )

        selected_candidates = candidates[:max_sources]

        if not selected_candidates:
            return ResearchSourcesResult(
                brief=brief_result.brief,
                model=brief_result.model,
                search_queries=search_queries,
                sources=[],
                total_sources=0,
                successful_extractions=0,
                failed_extractions=0,
            )

        extract_response = await self.tavily_service.extract(
            urls=[item["url"] for item in selected_candidates],
            extract_depth=extract_depth,
        )

        extracted_by_url = {
            self.normalize_url(item.get("url", "")): item
            for item in extract_response.get("results", [])
            if item.get("url")
        }

        failed_by_url = {
            self.normalize_url(item.get("url", "")): item
            for item in extract_response.get("failed_results", [])
            if item.get("url")
        }

        sources = []
        successful_extractions = 0
        failed_extractions = 0

        for candidate in selected_candidates:

            normalized_url = self.normalize_url(candidate["url"])
            extracted = extracted_by_url.get(normalized_url)
            failed = failed_by_url.get(normalized_url)

            raw_content = (
                extracted.get("raw_content") or extracted.get("content")
                if extracted
                else None
            )
            processed = process_extracted_content(raw_content)

            if extracted and processed["content"]:
                status = "success"
                error = None
                successful_extractions += 1
                favicon = extracted.get("favicon") or candidate.get("favicon")
            else:
                status = "failed"
                error = (
                    failed.get("error")
                    if failed and failed.get("error")
                    else "No content could be extracted."
                )
                failed_extractions += 1
                favicon = candidate.get("favicon")

            sources.append(
                ProcessedSource(
                    query=candidate["query"],
                    title=candidate["title"],
                    url=candidate["url"],
                    content=processed["content"],
                    score=candidate.get("score"),
                    published_date=candidate.get("published_date"),
                    favicon=favicon,
                    word_count=processed["word_count"],
                    character_count=processed["character_count"],
                    extraction_status=status,
                    extraction_error=error,
                )
            )

        return ResearchSourcesResult(
            brief=brief_result.brief,
            model=brief_result.model,
            search_queries=search_queries,
            sources=sources,
            total_sources=len(sources),
            successful_extractions=successful_extractions,
            failed_extractions=failed_extractions,
        )