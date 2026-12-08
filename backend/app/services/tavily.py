import httpx

from tavily import AsyncTavilyClient

from app.config import settings

TAVILY_BASE_URL = "https://api.tavily.com"

class TavilyError(Exception):
    """Raised when Tavily search fails."""

class TavilyConfigurationError(TavilyError):
    """Raised when Tavily is not configured."""

class TavilyRequestError(TavilyError):
    """Raised when a Tavily request fails."""

class TavilyService:

    def __init__(self):

        if not settings.TAVILY_API_KEY:
            raise TavilyConfigurationError("Tavily API key is not configured.")

        self.client = httpx.AsyncClient(
            base_url=TAVILY_BASE_URL,
            headers={
                "Authorization": f"Bearer {settings.TAVILY_API_KEY}"
            },
            timeout=60.0,
        )

    async def search(
        self,
        query: str,
        max_results: int = 5,
    ) -> list[dict]:

        payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
        }

        try:

            response = await self.client.post(
                "/search",
                json=payload,
            )

            response.raise_for_status()

            data = response.json()

            return data.get("results", [])
        
        except httpx.HTTPError as exc:
            raise TavilyRequestError(
                "Tavily search request failed."
            ) from exc

        except ValueError as exc:
            raise TavilyRequestError(
                "Tavily returned an invalid response."
            ) from exc
    

    async def extract(
        self,
        urls: list[str],
        extract_depth: str = "basic",
    ) -> dict:

        if not urls:
            return {
                "results": [],
                "failed_results": [],
            }

        if len(urls) > 20:

            raise ValueError(
                "Tavily supports a maximum of 20 URLs per extraction request."
            )

        payload = {
            "urls": urls,
            "extract_depth": extract_depth,
            "format": "markdown",
            "include_images": False,
            "include_favicon": True,
            "timeout": 60,
        }

        try:

            response = await self.client.post(
                "/extract",
                json=payload,
            )

            response.raise_for_status()

            return response.json()

        except httpx.HTTPError as exc:

            raise TavilyRequestError(
                "Tavily extraction request failed."
            ) from exc

        except ValueError as exc:

            raise TavilyRequestError(
                "Tavily returned an invalid extraction response."
            ) from exc

    async def close(self):

        client = getattr(self, "client", None)

        if client is not None:

            await client.aclose()