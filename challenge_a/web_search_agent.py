"""
AI Web Search Agent
Accepts a natural language query, searches the web via Tavily,
and uses an OpenAI LLM to synthesize a grounded answer with sources.
"""

import os
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from openai import OpenAI
from tavily import TavilyClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float


@dataclass
class AgentResponse:
    answer: str
    sources: list[dict[str, str]] = field(default_factory=list)
    query_used: str = ""  # the enriched query actually sent to Tavily
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TIME_SENSITIVE_KEYWORDS = (
    "this week",
    "today",
    "yesterday",
    "latest",
    "recent",
    "recently",
    "now",
    "current",
    "currently",
    "new",
    "just released",
    "released",
    "announced",
    "this month",
    "this year",
    "last week",
    "last month",
    "right now",
    "breaking",
    "upcoming",
    "tonight",
    "this morning",
)

MAX_CONTENT_CHARS = 1500  # truncate each result's content
MAX_SEARCH_ATTEMPTS = 2   # retry budget for Tavily
MAX_TOTAL_CONTEXT_CHARS = 8000  # total context fed to the LLM

SYSTEM_PROMPT_TEMPLATE = """\
You are a precise, factual research assistant.
Today's date is {today}.

RULES — follow these strictly:
1. Answer using ONLY the search results provided below.
2. Do NOT use your training data to add facts, names, dates, or version \
numbers that are not in the results.
3. Cite every factual claim with its source number, e.g. [1], [2].
4. If the results are insufficient, say so explicitly and summarise only \
what IS available.
5. Never invent URLs, model names, version numbers, or release dates.
6. Use short paragraphs and bullet points for readability.
"""

USER_PROMPT_TEMPLATE = """\
Question:
{query}

Search Results (use ONLY these):
{context}

Provide a comprehensive, well-structured answer following the rules above.
"""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class WebSearchAgent:
    """Search the web and return an LLM-synthesised, grounded answer."""

    def __init__(
        self,
        model: Optional[str] = None,
        max_results: int = 5,
        search_depth: str = "advanced",
        temperature: float = 0.1,
    ):
        self.tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        self.openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.max_results = max_results
        self.search_depth = search_depth
        self.temperature = temperature

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _now() -> datetime:
        """Single source of truth for the current time (mockable in tests)."""
        return datetime.now()

    def _today_str(self) -> str:
        return self._now().strftime("%B %d, %Y")

    def _is_time_sensitive(self, query: str) -> bool:
        lowered = query.lower()
        return any(kw in lowered for kw in TIME_SENSITIVE_KEYWORDS)

    def _enrich_query(self, query: str) -> str:
        """
        Append date context to time-sensitive queries so Tavily
        prioritises recent results.  Never rewrites explicit years
        the user typed intentionally.
        """
        if not self._is_time_sensitive(query):
            return query

        today = self._now()
        date_hint = f" as of {self._today_str()}"

        # For "this week" style queries, also add the date range
        lowered = query.lower()
        if "this week" in lowered or "last week" in lowered:
            week_start = today - timedelta(days=today.weekday())  # Monday
            week_end = week_start + timedelta(days=6)
            date_hint = (
                f" week of {week_start.strftime('%B %d')}–"
                f"{week_end.strftime('%B %d, %Y')}"
            )

        return query + date_hint

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3] + "..."

    @staticmethod
    def _deduplicate(results: list[SearchResult]) -> list[SearchResult]:
        """Remove results with duplicate URLs."""
        seen_urls: set[str] = set()
        unique: list[SearchResult] = []
        for r in results:
            normalized = r.url.rstrip("/")
            if normalized not in seen_urls:
                seen_urls.add(normalized)
                unique.append(r)
        return unique

    # ---- search ---------------------------------------------------------

    def search(self, query: str) -> tuple[list[SearchResult], str]:
        """
        Run a web search. Returns (results, enriched_query).
        Retries once on failure.
        """
        enriched = self._enrich_query(query)
        logger.info("Enriched query: %s", enriched)

        last_error: Optional[Exception] = None

        for attempt in range(1, MAX_SEARCH_ATTEMPTS + 1):
            try:
                response = self.tavily.search(
                    query=enriched,
                    search_depth=self.search_depth,
                    max_results=self.max_results,
                    include_raw_content=False,
                    include_answer=False,
                )
                results = [
                    SearchResult(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        content=self._truncate(
                            r.get("content", ""), MAX_CONTENT_CHARS
                        ),
                        score=r.get("score", 0.0),
                    )
                    for r in response.get("results", [])
                ]
                results = self._deduplicate(results)
                results.sort(key=lambda r: r.score, reverse=True)
                logger.info(
                    "Search returned %d results (attempt %d)",
                    len(results),
                    attempt,
                )
                return results, enriched

            except Exception as e:
                last_error = e
                logger.warning(
                    "Tavily search failed (attempt %d/%d): %s",
                    attempt,
                    MAX_SEARCH_ATTEMPTS,
                    e,
                )

        # All attempts exhausted
        raise RuntimeError(
            f"Tavily search failed after {MAX_SEARCH_ATTEMPTS} attempts: "
            f"{last_error}"
        )

    # ---- answer generation ----------------------------------------------

    def _build_context(self, results: list[SearchResult]) -> str:
        """Build a context string that fits within the token budget."""
        blocks: list[str] = []
        total = 0
        for i, r in enumerate(results):
            block = (
                f"[{i + 1}] Title: {r.title}\n"
                f"    URL: {r.url}\n"
                f"    Content: {r.content}"
            )
            if total + len(block) > MAX_TOTAL_CONTEXT_CHARS:
                logger.info(
                    "Context budget reached after %d/%d results", i, len(results)
                )
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)

    def generate_answer(
        self, query: str, results: list[SearchResult]
    ) -> str:
        """Send context + query to the LLM and return the answer text."""
        context = self._build_context(results)

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(today=self._today_str())
        user_prompt = USER_PROMPT_TEMPLATE.format(
            query=query, context=context
        )

        try:
            completion = self.openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=1200,
            )
            return completion.choices[0].message.content.strip()

        except Exception as e:
            logger.error("OpenAI call failed: %s", e)
            raise RuntimeError(f"LLM generation failed: {e}") from e

    # ---- public entrypoint ----------------------------------------------

    def run(self, query: str) -> AgentResponse:
        """End-to-end: enrich → search → synthesise → return."""
        try:
            results, enriched_query = self.search(query)

            if not results:
                return AgentResponse(
                    answer="No relevant results were found for your query.",
                    query_used=enriched_query,
                )

            answer = self.generate_answer(query, results)
            sources = [{"title": r.title, "url": r.url} for r in results]

            return AgentResponse(
                answer=answer,
                sources=sources,
                query_used=enriched_query,
            )

        except RuntimeError as e:
            logger.error("Agent run failed: %s", e)
            return AgentResponse(
                answer="Sorry, I encountered an error while processing your query.",
                error=str(e),
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    agent = WebSearchAgent()

    print(f"Model : {agent.model}")
    print(f"Date  : {agent._today_str()}")
    print("Type your message (Ctrl+C or 'exit' to quit):\n")

    while True:
        try:
            query = input("You: ").strip()
            if not query or query.lower() in ("exit", "quit"):
                break

            response = agent.run(query)

            if response.error:
                print(f"\n⚠️  Error: {response.error}\n")
                continue

            print(f"\n🔍 Query sent: {response.query_used}")
            print(f"\n{response.answer}\n")

            if response.sources:
                print("Sources:")
                for i, s in enumerate(response.sources, 1):
                    print(f"  [{i}] {s['title']}")
                    print(f"      {s['url']}")
                print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()