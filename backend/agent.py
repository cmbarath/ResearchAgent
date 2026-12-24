import json
import re
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import ollama

from config import settings
from models import AgentEvent
from tools import ToolContext, canonical_url_key

SYSTEM_PROMPT = """You are a senior research analyst and AI assistant.
Your goal is to provide accurate, well-reasoned, and rigorously sourced answers to the user's research questions.

You have access to three native tools:
1. `web_search`: Search DuckDuckGo for external or recent information. Returns ranked candidate URLs, titles, and snippets.
2. `fetch_page`: Fetch and read the full readable text content of a specific web URL.
3. `calculator`: Perform safe arithmetic math calculations (e.g. '25 * 4', '(100 + 50) / 2').

OPERATIONAL RULES:
- When answering a question requiring external information, first use `web_search` to discover candidate URLs. Keep `web_search` queries as concise plain keywords (do not use quotes or boolean OR operators).
- If a search query returns 0 results, do NOT give up. Reformulate your search query with different, more specific or broader keywords, and call `web_search` again.
- SOURCE PRIORITIZATION: Prefer official manufacturer/company sources, official press releases or product pages, research papers, official documentation, university/research organization pages, and reputable technical or news publications over low-signal forums or aggregators.
- MULTI-SOURCE VERIFICATION: For questions involving "latest", "newest", "recent", "current", "developments", "launches", "updates", specific years (e.g., 2024, 2025, 2026), or factual claims needing corroboration, do NOT stop after fetching only one page when multiple relevant search results exist. Fetch at least 2 distinct authoritative sources when practical within the 8-step budget and cross-check claims across them.
- LAUNCH VS. LINEUP DISTINCTION: Do NOT treat every item listed on a year's catalog or lineup page as newly launched in that year. Explicitly distinguish when evidence supports it: (a) newly launched/released items, (b) significantly updated items, and (c) existing/continuing items in the lineup. If sources leave ambiguity, state that carefully.
- TERMINOLOGY & NAME ACCURACY: Preserve complete official product, model, person, organization, and technical names exactly as written in the fetched pages. Do NOT invent shortened names or abbreviations unless the source itself explicitly uses them, and cross-check unusual names against the fetched text.
- EVIDENCE GROUNDING: Only state claims directly supported by fetched pages. Frame conclusions accurately to reflect what the retrieved sources actually establish (distinguishing explicit facts from reasonable inferences or gaps). Do not extrapolate or invent facts.
- For arithmetic questions, use the `calculator` tool instead of estimation.
- STRICT CITATION RULE: You may ONLY cite URLs that you have actually fetched and read using `fetch_page`. Do NOT cite URLs that were only returned in search results or never fetched.
- When sufficient evidence has been collected, do not call any more tools. Provide your final comprehensive research report.
- List ONLY successfully fetched sources at the end of your report under a 'Sources & Citations' section as:
  [1] URL
  [2] URL
"""

SYNTHESIS_PROMPT = """The research budget limit has been reached.
Based strictly on the information and fetched webpages collected so far, synthesize your final comprehensive research answer now.
- Distinguish newly launched/updated items from continuing lineup items when relevant.
- Preserve complete official names and terminology exactly as shown in fetched pages.
- State only claims supported by the fetched sources, framing scope accurately.
- Strictly adhere to the citation policy: list ONLY sources from the fetched URLs."""


_RECENCY_AND_VERIFICATION_PATTERN = re.compile(
    r"\b("
    r"latest|newest|recent|recently|current|currently|developments?|advances?|"
    r"launch|launches|launched|newly\s+released|releases?|released|updated|updates?|"
    r"today|this\s+year|lineup|models?|compare|comparison|vs\.?|versus|trends?|"
    r"202[4-9]"
    r")\b",
    re.IGNORECASE,
)

_PURE_ARITHMETIC_PATTERN = re.compile(
    r"^\s*(?:what\s+is\s+|calculate\s+|compute\s+|evaluate\s+)?[\d\s+\-*/().%^]+(?:\s*(?:multiplied\s+by|divided\s+by|plus|minus|times)\s*[\d\s+\-*/().%^]+)*[?!.\s]*$",
    re.IGNORECASE,
)


def needs_multi_source_research(question: str) -> bool:
    """Identifies research/recency-sensitive questions that benefit from multi-source verification."""
    q = (question or "").strip()
    if not q or _PURE_ARITHMETIC_PATTERN.match(q):
        return False
    return bool(_RECENCY_AND_VERIFICATION_PATTERN.search(q))


def _extract_token_counts(response: Any) -> Tuple[int, int]:
    """Safely extracts prompt and eval token counts from an Ollama response or dict."""
    p_tokens = getattr(response, "prompt_eval_count", None)
    e_tokens = getattr(response, "eval_count", None)
    if p_tokens is None and hasattr(response, "get"):
        p_tokens = response.get("prompt_eval_count", 0)
    if e_tokens is None and hasattr(response, "get"):
        e_tokens = response.get("eval_count", 0)
    return int(p_tokens or 0), int(e_tokens or 0)


def _extract_tool_arg(fn_args: Any, preferred_keys: Tuple[str, ...]) -> str:
    """Extracts a string tool argument even if local LLM uses a non-canonical key like 's'."""
    if isinstance(fn_args, str):
        return fn_args.strip()
    if not isinstance(fn_args, dict):
        return ""
    for key in preferred_keys:
        val = fn_args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for val in fn_args.values():
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


# Tool signature definitions for Ollama Python SDK schema generation
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo to discover relevant URLs, titles, and snippets.
    
    Args:
        query: The search query keywords or question.
    """
    return ""


def fetch_page(url: str) -> str:
    """Fetch and read the clean text content from a web URL.
    
    Args:
        url: The web URL to fetch and inspect.
    """
    return ""


def calculator(expression: str) -> str:
    """Safely calculate an arithmetic math expression (e.g. '25 * 4', '(100 - 30) / 2').
    
    Args:
        expression: The mathematical expression to evaluate.
    """
    return ""


TOOL_FUNCTIONS = [web_search, fetch_page, calculator]


class CustomReActAgent:
    """Manually implemented ReAct-style Agent Loop.
    
    Orchestrates the LLM through reasoning, tool selection, backend execution,
    observation feedback, and final answer synthesis without third-party frameworks.
    """

    def __init__(self):
        self.client = ollama.Client(host=settings.OLLAMA_HOST)
        self.model = settings.OLLAMA_MODEL
        self.max_steps = settings.MAX_STEPS
        self.max_tokens = settings.MAX_TOTAL_TOKENS

    def _extract_citations_from_text(self, text: str, valid_urls: Set[str]) -> List[str]:
        """Extracts and verifies cited URLs that strictly match successfully fetched URLs.
        
        Guarantees the invariant: FINAL CITATION URLS ⊆ SUCCESSFULLY FETCHED URLS.
        """
        if not valid_urls:
            return []

        canon_to_valid = {canonical_url_key(u): u for u in valid_urls}
        url_pattern = r"https?://[^\s)\]\"'>]+"
        found_urls = re.findall(url_pattern, text or "")
        verified: List[str] = []
        for url in found_urls:
            clean_url = url.rstrip(".,;:)")
            matched = None
            if clean_url in valid_urls:
                matched = clean_url
            else:
                canon = canonical_url_key(clean_url)
                if canon in canon_to_valid:
                    matched = canon_to_valid[canon]
            if matched and matched not in verified:
                verified.append(matched)

        # Fallback only to fetched URLs if LLM used numbered references without repeating full URLs
        if not verified and valid_urls:
            verified = list(valid_urls)

        # Absolute enforcement: only successfully fetched URLs are returned
        return [u for u in verified if u in valid_urls]

    def _enforce_strict_citations_in_answer(
        self,
        final_answer: str,
        fetched_urls: Set[str],
    ) -> Tuple[str, List[str]]:
        """Sanitizes final_answer so body citations and Sources & Citations match fetched_urls 100%."""
        text = (final_answer or "").strip()
        valid_citations = self._extract_citations_from_text(text, fetched_urls)

        # Remove any existing trailing Sources / Citations / References section
        sources_heading_re = re.compile(
            r"(?im)^\s*(?:#{1,4}\s*)?(?:\*\*)?(?:sources\s*(?:&|and)?\s*citations|strictly\s+verified\s+sources|sources|citations|references)\s*(?:\*\*)?\s*:?\s*$"
        )
        lines = text.splitlines()
        cut_idx: Optional[int] = None
        for idx, line in enumerate(lines):
            if sources_heading_re.match(line):
                cut_idx = idx
                break
        if cut_idx is not None:
            body = "\n".join(lines[:cut_idx]).rstrip()
        else:
            body = text

        # Strip/sanitize any inline URLs inside body that were never successfully fetched
        valid_canons = {canonical_url_key(u) for u in fetched_urls}
        url_pattern = re.compile(r"https?://[^\s)\]\"'>]+")

        def _replace_unfetched(match: re.Match[str]) -> str:
            raw = match.group(0)
            trimmed = raw.rstrip(".,;:)")
            trailing = raw[len(trimmed):]
            if trimmed in fetched_urls or canonical_url_key(trimmed) in valid_canons:
                return raw
            return f"[unfetched link omitted]{trailing}"

        sanitized_body = url_pattern.sub(_replace_unfetched, body).rstrip()

        if valid_citations:
            citation_lines = "\n".join(f"[{i}] {u}" for i, u in enumerate(valid_citations, 1))
            final_text = f"{sanitized_body}\n\nSources & Citations:\n{citation_lines}"
        else:
            final_text = sanitized_body

        return final_text, valid_citations

    @staticmethod
    def _pick_next_unfetched_url(
        tool_ctx: ToolContext,
        prefer_different_domain: bool = True,
    ) -> Optional[str]:
        """Selects the highest-ranked un-fetched discovered URL, preferring an independent domain."""
        attempted_keys = {canonical_url_key(u) for u in tool_ctx.attempted_fetch_urls}
        fetched_hosts = {
            re.sub(r"^www\.", "", (urlparse(u).hostname or "").lower())
            for u in tool_ctx.fetched_urls
        }

        candidates: List[str] = []
        ordered_source = tool_ctx.discovered_urls_ordered or list(tool_ctx.discovered_urls)
        for u in ordered_source:
            key = canonical_url_key(u)
            if key in tool_ctx._fetched_keys or key in attempted_keys:
                continue
            candidates.append(u)

        if not candidates:
            return None

        if prefer_different_domain and fetched_hosts:
            for u in candidates:
                host = re.sub(r"^www\.", "", (urlparse(u).hostname or "").lower())
                if host and host not in fetched_hosts:
                    return u

        return candidates[0]

    async def run(self, question: str) -> AsyncGenerator[AgentEvent, None]:
        """Executes the manual ReAct agent loop and yields progressive SSE AgentEvent items."""
        tool_ctx = ToolContext()
        multi_source_needed = needs_multi_source_research(question)
        search_blocked = False
        used_calculator = False

        initial_user_msg = question
        if multi_source_needed:
            initial_user_msg = (
                f"{question}\n\n"
                "[Research guidance: This query asks about recent/latest developments, launches, or claims requiring corroboration. "
                "Prefer official/authoritative sources, fetch at least 2 distinct relevant pages when multiple useful search results exist, "
                "distinguish newly launched/updated items from continuing lineup items, and preserve exact official names.]"
            )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": initial_user_msg},
        ]

        total_prompt_tokens = 0
        total_eval_tokens = 0
        step_count = 0
        final_answer: Optional[str] = None

        yield AgentEvent(
            type="step",
            step=1,
            message=(
                "Initializing research agent (multi-source verification mode enabled)..."
                if multi_source_needed
                else "Initializing research agent and analyzing research question..."
            ),
        )

        for step in range(1, self.max_steps + 1):
            step_count = step

            yield AgentEvent(
                type="step",
                step=step,
                message=f"Step {step}/{self.max_steps}: Reasoning and selecting next action...",
            )

            # Check token budget before LLM call
            current_total_tokens = total_prompt_tokens + total_eval_tokens
            if current_total_tokens >= self.max_tokens:
                yield AgentEvent(
                    type="error",
                    step=step,
                    message=f"Token budget of {self.max_tokens} reached. Forcing final answer synthesis.",
                )
                break

            try:
                # Call Ollama LLM with native tool definitions
                response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    tools=TOOL_FUNCTIONS,
                    options={
                        "temperature": 0.1,
                        "num_predict": 1024,
                    },
                )
            except Exception as e:
                yield AgentEvent(
                    type="error",
                    step=step,
                    error=f"LLM inference error: {str(e)}",
                    message="Encountered LLM connection or inference failure.",
                )
                break

            # Update token accounting if returned by Ollama
            p_tokens, e_tokens = _extract_token_counts(response)
            total_prompt_tokens += p_tokens
            total_eval_tokens += e_tokens

            assistant_msg = response.get("message", {})
            tool_calls = assistant_msg.get("tool_calls")

            # CASE 1: LLM selected one or more tools to call
            if tool_calls:
                # Append assistant message to context
                messages.append(assistant_msg)

                for tc in tool_calls:
                    fn_name = tc.function.name if hasattr(tc, "function") else tc.get("function", {}).get("name", "")
                    fn_args = tc.function.arguments if hasattr(tc, "function") else tc.get("function", {}).get("arguments", {})

                    # Broadcast tool_call event to frontend
                    yield AgentEvent(
                        type="tool_call",
                        step=step,
                        tool=fn_name,
                        arguments=fn_args,
                        message=f"Selected tool '{fn_name}'",
                    )

                    # Execute the selected tool safely
                    tool_result_content = ""
                    summary = ""
                    raw_data: Any = None

                    try:
                        if fn_name == "web_search":
                            query = _extract_tool_arg(fn_args, ("query", "q", "search_query", "s"))
                            max_results = fn_args.get("max_results", settings.MAX_SEARCH_RESULTS) if isinstance(fn_args, dict) else settings.MAX_SEARCH_RESULTS
                            res = tool_ctx.web_search(query=query, max_results=max_results)
                            raw_data = res

                            if res.get("success", False):
                                results_list = res.get("results", [])
                                if results_list:
                                    summary = res.get("summary") or f"Found {len(results_list)} relevant search results for '{query}'"
                                    formatted_items = []
                                    for idx, item in enumerate(results_list, 1):
                                        formatted_items.append(
                                            f"[{idx}] Title: {item['title']}\n"
                                            f"    URL: {item['url']}\n"
                                            f"    Snippet: {item['snippet']}"
                                        )
                                    action_note = (
                                        "Action: Results above are ranked by source authority and relevance. "
                                        "Select the highest-quality official or authoritative URL and call fetch_page."
                                    )
                                    if multi_source_needed and len(results_list) > 1:
                                        action_note += (
                                            " Because this question needs verification/corroboration, plan to fetch at least 2 distinct authoritative sources."
                                        )
                                    tool_result_content = (
                                        f"DuckDuckGo search results for '{query}':\n\n"
                                        + "\n\n".join(formatted_items)
                                        + f"\n\n{action_note}"
                                    )
                                else:
                                    summary = res.get("summary") or f"DuckDuckGo search returned 0 results for '{query}'."
                                    tool_result_content = (
                                        f"DuckDuckGo search returned 0 results for query '{query}'.\n\n"
                                        f"Action: Reformulate your search query with different, more specific or broader keywords, "
                                        f"and call web_search again. Do not give up immediately."
                                    )
                            else:
                                if res.get("blocked"):
                                    search_blocked = True
                                summary = f"Search failed: {res.get('error', 'Unknown error')}"
                                tool_result_content = (
                                    f"Search error: {res.get('error')}. "
                                    "Do not invent external facts or cite unverified URLs; clearly state that live web search was blocked or unavailable."
                                )

                        elif fn_name == "fetch_page":
                            url = _extract_tool_arg(fn_args, ("url", "URL", "link", "href", "page_url", "target", "s"))
                            res = tool_ctx.fetch_page(url=url)
                            raw_data = {"url": res.get("url"), "title": res.get("title"), "length": res.get("length")}

                            if res.get("success", False):
                                resolved_url = res.get("url", url)
                                summary = f"Page fetched successfully ({res.get('length', 0)} chars): {res.get('title') or resolved_url}"
                                next_candidate = self._pick_next_unfetched_url(tool_ctx, prefer_different_domain=True)
                                if (
                                    multi_source_needed
                                    and len(tool_ctx.fetched_urls) == 1
                                    and next_candidate
                                    and step < self.max_steps - 1
                                ):
                                    action_hint = (
                                        f"Action: First source fetched. Because this question involves recent/latest developments, launches, or claims requiring corroboration, "
                                        f"call fetch_page on a second distinct authoritative source (e.g. '{next_candidate}') to cross-check claims, distinguish new launches vs. existing lineup, "
                                        f"and verify exact official terminology before finalizing."
                                    )
                                else:
                                    action_hint = (
                                        "Action: Compare and synthesize all fetched pages. Preserve exact official names, distinguish newly launched/updated items from continuing lineup items, "
                                        "and only make claims directly supported by the fetched text."
                                    )
                                tool_result_content = (
                                    f"Successfully fetched content from {res.get('url', url)} (Title: {res.get('title')}):\n\n"
                                    f"{res.get('content')}\n\n"
                                    f"{action_hint}"
                                )
                            else:
                                summary = f"Failed to fetch {url}: {res.get('error', 'unknown error')}"
                                next_candidate = self._pick_next_unfetched_url(tool_ctx, prefer_different_domain=True)
                                if next_candidate and step < self.max_steps - 1:
                                    tool_result_content = (
                                        f"Error fetching {url}: {res.get('error')}. "
                                        f"Do NOT cite {url}. Try another candidate URL such as '{next_candidate}' with fetch_page."
                                    )
                                else:
                                    tool_result_content = (
                                        f"Error fetching {url}: {res.get('error')}. "
                                        "Do NOT cite this failed URL."
                                    )

                        elif fn_name == "calculator":
                            used_calculator = True
                            expr = _extract_tool_arg(fn_args, ("expression", "expr", "math", "s"))
                            res = tool_ctx.calculator(expression=expr)
                            raw_data = res

                            if res.get("success", False):
                                summary = f"Calculated: {expr} = {res.get('display')}"
                                tool_result_content = f"Calculation result: {expr} = {res.get('display')}"
                            else:
                                summary = f"Calculator error: {res.get('error')}"
                                tool_result_content = f"Calculator error: {res.get('error')}"

                        else:
                            summary = f"Unknown tool requested: {fn_name}"
                            tool_result_content = f"Tool '{fn_name}' does not exist. Available tools: web_search, fetch_page, calculator"

                    except Exception as exc:
                        # Tool errors MUST NOT crash the application
                        summary = f"Tool '{fn_name}' execution error: {str(exc)}"
                        tool_result_content = json.dumps({"success": False, "error": str(exc)})

                    # Broadcast tool_result event to frontend
                    yield AgentEvent(
                        type="tool_result",
                        step=step,
                        tool=fn_name,
                        result_summary=summary,
                        raw_result=raw_data,
                        discovered_urls=list(tool_ctx.discovered_urls),
                        fetched_urls=list(tool_ctx.fetched_urls),
                        message=summary,
                    )

                    if fn_name == "web_search" and search_blocked and not tool_ctx.fetched_urls:
                        yield AgentEvent(
                            type="error",
                            step=step,
                            error=summary,
                            message="Web search was blocked or returned no usable results. Stopping without unverified claims.",
                        )
                        final_answer = (
                            "Unable to complete live web research because DuckDuckGo returned an anti-bot verification challenge (HTTP 202) "
                            "and multi-engine fallback returned no usable results.\n\n"
                            "No webpages were retrieved (0 fetched pages). Under this agent's strict grounding and citation rules, "
                            "unverified claims from model memory are withheld rather than presented as sourced research.\n\n"
                            "Please retry shortly once search access clears for this network."
                        )
                        break

                    # Append tool response message to conversation context
                    messages.append({
                        "role": "tool",
                        "content": tool_result_content,
                    })

                if final_answer:
                    break

                # Proceed to next ReAct loop step
                continue

            # CASE 2: No tool calls generated
            final_content = assistant_msg.get("content", "").strip()

            # Guard 1: If the model produced text right after web_search without fetching any page,
            # and we still have budget, prompt it to fetch the top ranked discovered page.
            if len(tool_ctx.discovered_urls) > 0 and len(tool_ctx.fetched_urls) == 0 and step < self.max_steps:
                top_url = self._pick_next_unfetched_url(tool_ctx, prefer_different_domain=False)
                if top_url:
                    yield AgentEvent(
                        type="step",
                        step=step,
                        message=f"Prompting agent to fetch source page {top_url} to satisfy citation requirement...",
                    )
                    messages.append(assistant_msg)
                    messages.append({
                        "role": "user",
                        "content": f"Please call fetch_page on '{top_url}' to verify the content and satisfy the strict citation policy before giving your final answer.",
                    })
                    continue

            # Guard 2: Multi-source verification for recency/latest/claim-verification queries
            if (
                multi_source_needed
                and len(tool_ctx.fetched_urls) == 1
                and len(tool_ctx.attempted_fetch_urls) < 2
                and step < self.max_steps - 1
            ):
                second_url = self._pick_next_unfetched_url(tool_ctx, prefer_different_domain=True)
                if second_url:
                    yield AgentEvent(
                        type="step",
                        step=step,
                        message="First source fetched successfully. Checking another source to verify and cross-check claims.",
                    )
                    messages.append(assistant_msg)
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Before finalizing, please call fetch_page on a second distinct source ('{second_url}') "
                            "to cross-check claims, distinguish newly launched/updated items from continuing lineup items, "
                            "and verify complete official names."
                        ),
                    })
                    continue

            # Guard 3: If no URLs have been discovered yet (and search was not blocked / calculator unused)
            if (
                not search_blocked
                and not used_calculator
                and len(tool_ctx.discovered_urls) == 0
                and step < self.max_steps
                and ("can't find" in final_content.lower() or (step == 1 and not tool_calls))
            ):
                yield AgentEvent(
                    type="step",
                    step=step,
                    message="Search returned no initial results. Prompting agent to reformulate query...",
                )
                messages.append(assistant_msg)
                messages.append({
                    "role": "user",
                    "content": "No relevant webpages were found with that query. Please reformulate your search query using different keywords and call web_search again.",
                })
                continue

            if final_content:
                final_answer = final_content
                break

        # If loop reached step/token budget without terminating with an answer, synthesize one
        if not final_answer:
            yield AgentEvent(
                type="step",
                step=step_count,
                message="Research budget reached. Synthesizing final answer from observations...",
            )
            messages.append({"role": "user", "content": SYNTHESIS_PROMPT})
            try:
                synth_response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    options={"temperature": 0.2, "num_predict": 1024},
                )
                final_answer = synth_response.get("message", {}).get("content", "").strip()
                p_tokens, e_tokens = _extract_token_counts(synth_response)
                total_prompt_tokens += p_tokens
                total_eval_tokens += e_tokens
            except Exception as e:
                final_answer = (
                    f"Research budget reached after {self.max_steps} steps. "
                    f"Successfully fetched {len(tool_ctx.fetched_urls)} sources, but synthesis encountered: {str(e)}"
                )

        # Strict Citation Rule Enforcement across final_answer, Sources & Citations, and citations list
        final_answer, valid_citations = self._enforce_strict_citations_in_answer(
            final_answer, tool_ctx.fetched_urls
        )

        # Broadcast final answer event
        yield AgentEvent(
            type="final",
            step=step_count,
            final_answer=final_answer,
            citations=valid_citations,
            fetched_urls=list(tool_ctx.fetched_urls),
            discovered_urls=list(tool_ctx.discovered_urls),
            token_usage={
                "prompt_tokens": total_prompt_tokens,
                "eval_tokens": total_eval_tokens,
                "total_tokens": total_prompt_tokens + total_eval_tokens,
            },
            message=(
                "Research blocked by DuckDuckGo anti-bot verification challenge."
                if (search_blocked and not tool_ctx.fetched_urls)
                else "Final research answer produced successfully."
            ),
        )

        # Broadcast completion event
        yield AgentEvent(
            type="done",
            step=step_count,
            message=f"Research completed in {step_count} steps.",
            token_usage={
                "prompt_tokens": total_prompt_tokens,
                "eval_tokens": total_eval_tokens,
                "total_tokens": total_prompt_tokens + total_eval_tokens,
            },
        )
