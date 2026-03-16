"""
Evidence Searcher — Stage 2 of the Real-Time Reasoning Engine.

For each sub-question requiring live data, generates diverse search queries,
fetches and parses web results, scores them, extracts claims with source
attribution, and deduplicates.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any, Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

from reasoning_engine.models import (
    ConfidenceLevel,
    Evidence,
    EvidencePackage,
    ReasoningDAG,
    SearchResult,
    SubQuestion,
)
from reasoning_engine.provider import LLMProvider

logger = logging.getLogger(__name__)

# ─── Constants ───────────────────────────────────────────────────────────────

HTTP_TIMEOUT_SECONDS: int = 10

USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

DUCKDUCKGO_URL: str = "https://html.duckduckgo.com/html/?q={query}"

MAX_RESULTS_PER_QUERY: int = 5

MAX_SEARCH_QUERIES: int = 3

DEDUP_SIMILARITY_THRESHOLD: float = 0.80

# ─── LLM Prompts ─────────────────────────────────────────────────────────────

QUERY_GENERATION_SYSTEM: str = (
    "You are a search query strategist. Your job is to generate diverse "
    "search queries that approach a question from different angles. "
    "Each query should target a different facet of the question — different "
    "sources, different framings, or different aspects. "
    "Do NOT just rephrase the same query. Aim for genuinely different angles "
    "that would surface complementary results."
)

QUERY_GENERATION_PROMPT: str = (
    "Generate exactly {count} diverse search queries for the following sub-question.\n\n"
    "Sub-question: {question}\n"
    "Type: {question_type}\n\n"
    "Return a JSON object with a single key \"queries\" containing a list of "
    "exactly {count} query strings. Example:\n"
    '{{"queries": ["query one", "query two", "query three"]}}'
)

CLAIM_EXTRACTION_SYSTEM: str = (
    "You are a precise evidence extractor. Given search results, you extract "
    "specific factual claims with source attribution. Each claim should be:\n"
    "- A single, verifiable factual statement\n"
    "- Attributed to a specific source (by index)\n"
    "- Assigned a confidence level based on source reliability and specificity\n\n"
    "Confidence levels:\n"
    '- "high": Well-established fact from authoritative source\n'
    '- "medium": Likely accurate but from less authoritative source or less specific\n'
    '- "low": Plausible but poorly sourced or vague\n'
    '- "uncertain": Speculative, contested, or from unreliable source'
)

CLAIM_EXTRACTION_PROMPT: str = (
    "Extract specific factual claims from these search results that are "
    "relevant to answering the sub-question.\n\n"
    "Sub-question: {question}\n\n"
    "Search results:\n{results}\n\n"
    "Return a JSON object with a single key \"claims\" containing a list of objects, "
    "each with:\n"
    '- "claim": the factual claim (string)\n'
    '- "source_index": which search result this came from (0-based integer)\n'
    '- "confidence": one of "high", "medium", "low", "uncertain"\n\n'
    "Extract up to 10 claims. Focus on the most relevant and specific facts.\n"
    "Example:\n"
    '{{"claims": [{{"claim": "X happened in 2024", "source_index": 0, "confidence": "high"}}]}}'
)


# ─── Internal Helpers ─────────────────────────────────────────────────────────


def _compute_keyword_overlap(query: str, text: str) -> float:
    """Compute keyword overlap between a query and text, returning a 0-1 score."""
    query_words = set(re.findall(r"\w+", query.lower()))
    text_words = set(re.findall(r"\w+", text.lower()))

    if not query_words:
        return 0.0

    overlap = query_words & text_words
    return len(overlap) / len(query_words)


def _word_set(text: str) -> set[str]:
    """Extract a normalized set of words from text."""
    return set(re.findall(r"\w+", text.lower()))


def _text_similarity(a: str, b: str) -> float:
    """Compute Jaccard-like word overlap between two strings."""
    words_a = _word_set(a)
    words_b = _word_set(b)

    if not words_a and not words_b:
        return 1.0
    if not words_a or not words_b:
        return 0.0

    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


def _format_results_for_llm(results: list[SearchResult]) -> str:
    """Format search results into a numbered list for LLM consumption."""
    parts: list[str] = []
    for i, r in enumerate(results):
        parts.append(
            f"[{i}] Title: {r.title}\n"
            f"    URL: {r.url}\n"
            f"    Snippet: {r.snippet}"
        )
    return "\n\n".join(parts)


# ─── Core Functions ───────────────────────────────────────────────────────────


async def _generate_search_queries(
    sub_question: SubQuestion,
    provider: LLMProvider,
) -> list[str]:
    """Use the LLM to generate diverse search queries for a sub-question.

    Returns:
        A list of search query strings (up to MAX_SEARCH_QUERIES).

    Raises:
        Nothing — falls back to the raw sub-question text on any failure.
    """
    try:
        prompt = QUERY_GENERATION_PROMPT.format(
            count=MAX_SEARCH_QUERIES,
            question=sub_question.text,
            question_type=sub_question.type.value,
        )

        response = await provider.complete_json(
            system=QUERY_GENERATION_SYSTEM,
            prompt=prompt,
            temperature=0.5,
            max_tokens=512,
        )

        queries: list[str] = response.get("queries", [])

        # Validate we got strings
        queries = [q for q in queries if isinstance(q, str) and q.strip()]

        if not queries:
            logger.warning(
                "LLM returned no valid queries for sub-question '%s', "
                "falling back to raw text.",
                sub_question.id,
            )
            return [sub_question.text]

        return queries[:MAX_SEARCH_QUERIES]

    except Exception:
        logger.exception(
            "Failed to generate search queries for sub-question '%s'. "
            "Falling back to raw text.",
            sub_question.id,
        )
        return [sub_question.text]


async def _fetch_and_parse(query: str) -> list[SearchResult]:
    """Fetch search results from DuckDuckGo HTML and parse them.

    Uses requests (synchronous, run in executor to avoid blocking the event loop)
    with BeautifulSoup for HTML parsing.

    Returns:
        Up to MAX_RESULTS_PER_QUERY SearchResult objects, sorted by relevance.
    """
    loop = asyncio.get_running_loop()

    def _do_fetch() -> list[SearchResult]:
        url = DUCKDUCKGO_URL.format(query=quote_plus(query))
        headers = {"User-Agent": USER_AGENT}

        try:
            resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
            resp.raise_for_status()
        except requests.RequestException:
            logger.exception("HTTP request failed for query: %s", query)
            return []

        try:
            soup = BeautifulSoup(resp.text, "html.parser")
        except Exception:
            logger.exception("HTML parsing failed for query: %s", query)
            return []

        results: list[SearchResult] = []

        # DuckDuckGo HTML results are in <div class="result"> blocks
        result_divs = soup.find_all("div", class_="result")
        if not result_divs:
            # Fallback: try finding result links directly
            result_divs = soup.find_all("div", class_="results_links")

        for div in result_divs:
            try:
                # Extract title and URL from the anchor tag
                title_tag = div.find("a", class_="result__a")
                if not title_tag:
                    continue

                title = title_tag.get_text(strip=True)
                href = title_tag.get("href", "")

                if not title or not href:
                    continue

                # Ensure URL is absolute
                raw_url = str(href)
                if raw_url.startswith("//"):
                    raw_url = "https:" + raw_url

                # Extract snippet
                snippet_tag = div.find("a", class_="result__snippet") or div.find(
                    "td", class_="result__snippet"
                )
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""

                # Score relevance based on keyword overlap with query
                combined_text = f"{title} {snippet}"
                relevance = _compute_keyword_overlap(query, combined_text)

                results.append(
                    SearchResult(
                        url=raw_url,
                        title=title,
                        snippet=snippet,
                        relevance_score=round(min(relevance, 1.0), 3),
                        recency_score=0.5,  # Default — cannot reliably determine date
                    )
                )
            except Exception:
                logger.debug("Skipping malformed result div in query: %s", query)
                continue

        # Sort by relevance descending, return top N
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results[:MAX_RESULTS_PER_QUERY]

    return await loop.run_in_executor(None, _do_fetch)


async def _extract_claims(
    results: list[SearchResult],
    sub_question: SubQuestion,
    provider: LLMProvider,
) -> list[Evidence]:
    """Use the LLM to extract factual claims from search results.

    Returns:
        A list of Evidence objects with source attribution and confidence.
    """
    if not results:
        return []

    formatted = _format_results_for_llm(results)
    prompt = CLAIM_EXTRACTION_PROMPT.format(
        question=sub_question.text,
        results=formatted,
    )

    try:
        response = await provider.complete_json(
            system=CLAIM_EXTRACTION_SYSTEM,
            prompt=prompt,
            temperature=0.2,
            max_tokens=2048,
        )
    except Exception:
        logger.exception(
            "LLM claim extraction failed for sub-question '%s'.",
            sub_question.id,
        )
        return []

    claims_raw: list[dict[str, Any]] = response.get("claims", [])
    evidences: list[Evidence] = []

    confidence_map: dict[str, ConfidenceLevel] = {
        "high": ConfidenceLevel.HIGH,
        "medium": ConfidenceLevel.MEDIUM,
        "low": ConfidenceLevel.LOW,
        "uncertain": ConfidenceLevel.UNCERTAIN,
    }

    for item in claims_raw:
        try:
            claim_text = item.get("claim", "")
            source_idx = int(item.get("source_index", 0))
            conf_str = str(item.get("confidence", "medium")).lower()

            if not claim_text:
                continue

            # Clamp source index to valid range
            if source_idx < 0 or source_idx >= len(results):
                source_idx = 0

            confidence = confidence_map.get(conf_str, ConfidenceLevel.MEDIUM)

            evidences.append(
                Evidence(
                    claim=claim_text,
                    source=results[source_idx],
                    confidence=confidence,
                )
            )
        except Exception:
            logger.debug("Skipping malformed claim entry: %s", item)
            continue

    return evidences


def _deduplicate(evidences: list[Evidence]) -> list[Evidence]:
    """Remove near-duplicate claims based on word overlap.

    If two claims share more than DEDUP_SIMILARITY_THRESHOLD of their words
    (Jaccard similarity), the one with lower confidence is dropped.
    """
    if not evidences:
        return []

    # Sort by confidence descending so we keep higher-confidence claims
    sorted_evidences = sorted(
        evidences,
        key=lambda e: e.confidence.score,
        reverse=True,
    )

    kept: list[Evidence] = []

    for candidate in sorted_evidences:
        is_duplicate = False
        for existing in kept:
            similarity = _text_similarity(candidate.claim, existing.claim)
            if similarity > DEDUP_SIMILARITY_THRESHOLD:
                is_duplicate = True
                break

        if not is_duplicate:
            kept.append(candidate)

    return kept


# ─── Public Interface ─────────────────────────────────────────────────────────


async def search_evidence(
    sub_question: SubQuestion,
    provider: LLMProvider,
) -> EvidencePackage:
    """Gather evidence for a single sub-question.

    Generates diverse search queries, fetches results, extracts claims,
    and deduplicates. Degrades gracefully on any failure.

    Args:
        sub_question: The sub-question to find evidence for.
        provider: LLM provider for query generation and claim extraction.

    Returns:
        An EvidencePackage with all gathered evidence (or failure info).
    """
    # If the sub-question doesn't need live data, return empty package
    if not sub_question.requires_live_data:
        return EvidencePackage(
            sub_question_id=sub_question.id,
            search_queries=[],
            evidences=[],
            search_failed=False,
        )

    try:
        # Step 1: Generate diverse search queries
        queries = await _generate_search_queries(sub_question, provider)

        # Step 2: Fetch and parse results for all queries in parallel
        fetch_tasks = [_fetch_and_parse(q) for q in queries]
        all_result_lists: list[list[SearchResult]] = await asyncio.gather(
            *fetch_tasks, return_exceptions=False
        )

        # Flatten results across all queries
        all_results: list[SearchResult] = []
        for result_list in all_result_lists:
            all_results.extend(result_list)

        if not all_results:
            logger.warning(
                "No search results found for sub-question '%s'.",
                sub_question.id,
            )
            return EvidencePackage(
                sub_question_id=sub_question.id,
                search_queries=queries,
                evidences=[],
                search_failed=True,
                failure_reason="No search results returned for any query.",
            )

        # Step 3: Extract claims from search results
        evidences = await _extract_claims(all_results, sub_question, provider)

        # Step 4: Deduplicate
        evidences = _deduplicate(evidences)

        return EvidencePackage(
            sub_question_id=sub_question.id,
            search_queries=queries,
            evidences=evidences,
            search_failed=False,
        )

    except Exception as exc:
        logger.exception(
            "Evidence search failed for sub-question '%s'.",
            sub_question.id,
        )
        return EvidencePackage(
            sub_question_id=sub_question.id,
            search_queries=[],
            evidences=[],
            search_failed=True,
            failure_reason=f"Search failed: {exc}",
        )


async def gather_all_evidence(
    dag: ReasoningDAG,
    provider: LLMProvider,
    on_evidence: Optional[Callable[[str, EvidencePackage], Any]] = None,
) -> dict[str, EvidencePackage]:
    """Gather evidence for all sub-questions in the DAG.

    Sub-questions that don't require live data get an empty EvidencePackage
    with search_failed=False. All sub-questions requiring live data are
    searched in parallel.

    Args:
        dag: The reasoning DAG with all sub-questions.
        provider: LLM provider for query generation and claim extraction.
        on_evidence: Optional callback invoked with (sub_question_id, package)
                     after each sub-question's evidence is gathered.

    Returns:
        A mapping from sub-question ID to its EvidencePackage.
    """
    results: dict[str, EvidencePackage] = {}

    async def _process_sub_question(sq: SubQuestion) -> tuple[str, EvidencePackage]:
        package = await search_evidence(sq, provider)
        if on_evidence is not None:
            try:
                result = on_evidence(sq.id, package)
                # Support async callbacks
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception(
                    "on_evidence callback failed for sub-question '%s'.",
                    sq.id,
                )
        return sq.id, package

    # Launch all sub-questions in parallel
    tasks = [_process_sub_question(sq) for sq in dag.sub_questions]
    completed = await asyncio.gather(*tasks, return_exceptions=True)

    for item in completed:
        if isinstance(item, BaseException):
            # This shouldn't happen since search_evidence catches exceptions,
            # but handle it defensively.
            logger.error("Unexpected error in gather_all_evidence: %s", item)
            continue

        sq_id, package = item
        results[sq_id] = package

    return results
