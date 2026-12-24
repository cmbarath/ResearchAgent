import ast
import ipaddress
import operator
import re
import urllib.parse
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.http_client import HttpClient

from config import settings

# ---------------------------------------------------------
# Safe AST Calculator Implementation
# ---------------------------------------------------------

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluates safe mathematical AST nodes."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Constant of type {type(node.value).__name__} is not allowed")

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in SAFE_OPERATORS:
            operand = _eval_ast_node(node.operand)
            return SAFE_OPERATORS[op_type](operand)
        raise ValueError(f"Unsupported unary operator: {op_type.__name__}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type in SAFE_OPERATORS:
            left = _eval_ast_node(node.left)
            right = _eval_ast_node(node.right)

            # Prevent exponential Denial of Service
            if op_type is ast.Pow:
                if isinstance(right, (int, float)) and abs(right) > 500:
                    raise ValueError("Exponent too large (max allowed: 500)")
                if isinstance(left, (int, float)) and abs(left) > 10000 and right > 10:
                    raise ValueError("Calculation exceeds safe magnitude")

            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ZeroDivisionError("Division by zero")

            return SAFE_OPERATORS[op_type](left, right)
        raise ValueError(f"Unsupported binary operator: {op_type.__name__}")

    raise ValueError(f"Disallowed expression node: {type(node).__name__}")


def safe_calculate(expression: str) -> Dict[str, Any]:
    """Safely calculates the result of an arithmetic expression without eval()."""
    clean_expr = expression.strip()
    if not clean_expr:
        return {"success": False, "error": "Expression is empty"}

    try:
        parsed = ast.parse(clean_expr, mode="eval")
        result = _eval_ast_node(parsed)
        # Format clean int if whole number
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return {
            "success": True,
            "expression": clean_expr,
            "result": result,
            "display": str(result),
        }
    except ZeroDivisionError:
        return {"success": False, "error": "Division by zero"}
    except (SyntaxError, ValueError, TypeError) as e:
        return {"success": False, "error": f"Invalid arithmetic expression: {str(e)}"}
    except OverflowError:
        return {"success": False, "error": "Arithmetic overflow: number too large"}
    except Exception as e:
        return {"success": False, "error": f"Calculator error: {str(e)}"}


# ---------------------------------------------------------
# URL Normalization & SSRF Prevention
# ---------------------------------------------------------

PRIVATE_IP_RANGES = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]


def normalize_url(url: str) -> str:
    """Normalizes and extracts clean http/https URL string from LLM inputs.
    
    Handles artifacts such as '[https://...]', 'url: https://...', 's: [https://...]'.
    """
    if not url or not isinstance(url, str):
        return ""
    u = url.strip().strip("\"'`<>[]()")
    if u.lower().startswith("url:"):
        u = u[4:].strip()
    if u.lower().startswith("s:"):
        u = u[2:].strip()
    u = u.strip("\"'`<>[]()")
    m = re.search(r"https?://[^\s)\]\"'>]+", u)
    if m:
        return m.group(0).rstrip(".,;:)")
    return u


_TRACKING_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref_src",
}


def canonical_url_key(url: str) -> str:
    """Computes a canonical key for safe URL deduplication without mutating security checks."""
    clean = normalize_url(url)
    if not clean:
        return ""
    try:
        parsed = urlparse(clean)
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/")
        query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        filtered_pairs = [
            (k, v) for k, v in query_pairs if k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        filtered_pairs.sort()
        query = urllib.parse.urlencode(filtered_pairs)
        return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))
    except Exception:
        return clean.lower()


def validate_url(url: str) -> tuple[bool, Optional[str]]:
    """Validates that a URL is well-formed http/https and prevents SSRF."""
    if not url or not isinstance(url, str):
        return False, "URL must be a non-empty string"

    url = normalize_url(url)
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Failed to parse URL"

    if parsed.scheme.lower() not in ("http", "https"):
        return False, "Only HTTP and HTTPS URLs are permitted"

    hostname = parsed.hostname
    if not hostname:
        return False, "URL missing valid hostname"

    # Check for localhost variations
    if hostname.lower() in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False, "Access to localhost/internal addresses is forbidden"

    # Check if hostname is an IP address in private ranges
    try:
        ip = ipaddress.ip_address(hostname)
        for net in PRIVATE_IP_RANGES:
            if ip in net:
                return False, f"Access to private/local network ({ip}) is forbidden"
    except ValueError:
        # Hostname is a domain name, which is normal
        pass

    return True, None


# ---------------------------------------------------------
# Query Reformulation & Source Ranking Helpers (DuckDuckGo only)
# ---------------------------------------------------------

class DuckDuckGoBlockedError(Exception):
    """Raised when DuckDuckGo returns an anti-bot verification challenge or rate limit."""


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "explain", "find", "for", "from", "give", "how", "in", "is", "it", "me",
    "of", "on", "or", "please", "search", "tell", "that", "the", "this",
    "to", "what", "when", "where", "which", "who", "why", "with", "you",
}

_LOW_PRIORITY_DOMAINS = (
    "pinterest.", "quora.com", "facebook.com", "instagram.com",
    "tiktok.com", "answers.com", "ask.com",
)

_AUTHORITATIVE_DOMAINS = (
    "arxiv.org", "acm.org", "ieee.org", "nature.com", "science.org",
    "nih.gov", "github.com", "wikipedia.org",
)


def generate_ddg_reformulations(query: str) -> List[str]:
    """Generates up to 3 bounded search queries for zero/weak search results."""
    candidates = [query.strip()]

    # Attempt 2: Strip quotes, boolean OR alternatives, conversational filler, and punctuation
    cleaned = query.strip()
    if re.search(r"\s+OR\s+", cleaned):
        cleaned = re.split(r"\s+OR\s+", cleaned, maxsplit=1)[0]
    cleaned = re.sub(
        r"^(what\s+are\s+the|what\s+is\s+the|tell\s+me\s+about|find\s+|search\s+for|can\s+you\s+explain|give\s+me)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[\"'`?!.,;:]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if cleaned and cleaned.lower() != query.strip().lower() and cleaned not in candidates:
        candidates.append(cleaned)

    # Attempt 3: Concise keyword expansion
    if "llm" in cleaned.lower():
        expanded = re.sub(r"\bllm\b", "large language models", cleaned, flags=re.IGNORECASE)
        if expanded not in candidates:
            candidates.append(expanded)
    else:
        core_tokens = [t for t in cleaned.split() if t.lower() not in _STOPWORDS]
        concise = " ".join(core_tokens[:8]).strip()
        if concise and concise.lower() != cleaned.lower() and concise not in candidates:
            candidates.append(concise)
        else:
            research_variant = f"{cleaned} overview".strip()
            if research_variant not in candidates:
                candidates.append(research_variant)

    return candidates[:3]


def score_search_result(query: str, item: Dict[str, str]) -> float:
    """Scores a search result generically by source authority, official domain match, and query relevance."""
    url = item.get("url", "")
    title = item.get("title", "")
    snippet = item.get("snippet", "")

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    title_l = title.lower()
    text_l = f"{title_l} {snippet.lower()} {path}"

    raw_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) >= 3]
    query_tokens = [t for t in raw_tokens if t not in _STOPWORDS]
    year_tokens = [t for t in query_tokens if re.fullmatch(r"20\d{2}", t)]

    score = 0.0

    # 1. Official company / entity domain match (generic token match against host)
    host_base = re.sub(r"^www\.", "", host)
    entity_tokens = [
        t for t in query_tokens
        if not re.fullmatch(r"20\d{2}", t)
        and t not in {"latest", "newest", "recent", "current", "new", "models", "model", "developments", "updates", "launches", "today", "year"}
    ]
    if entity_tokens:
        joined_two = [
            f"{entity_tokens[i]}{entity_tokens[i + 1]}"
            for i in range(len(entity_tokens) - 1)
        ]
        if any(pair in host_base.replace("-", "") for pair in joined_two):
            score += 5.0
        else:
            host_matches = sum(1 for t in entity_tokens if len(t) >= 4 and t in host_base)
            score += min(3.5, host_matches * 2.0)

    # 2. Authoritative academic / government / documentation / press subdomains
    if host.endswith((".gov", ".edu")) or any(auth in host for auth in _AUTHORITATIVE_DOMAINS):
        score += 3.0
    elif host.endswith(".org"):
        score += 1.5

    if host.startswith(("docs.", "developer.", "press.", "newsroom.", "research.", "blog.")):
        score += 2.0

    # 3. Official press release / launch / product / research signals
    if any(kw in path or kw in title_l for kw in ("press", "newsroom", "announcement", "official", "launch", "release", "paper", "research")):
        score += 1.5

    # 4. Query term & year coverage
    for tok in query_tokens:
        if tok in text_l:
            score += 0.5
    for yr in year_tokens:
        if yr in text_l or yr in url:
            score += 1.0

    # 5. De-prioritize low-signal social/Q&A aggregators
    if any(low in host for low in _LOW_PRIORITY_DOMAINS):
        score -= 2.5

    return score


def rank_search_results(query: str, results: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Orders search results by generic source quality and relevance while preserving ties."""
    return sorted(results, key=lambda item: score_search_result(query, item), reverse=True)


# ---------------------------------------------------------
# Tool Registry & Execution Context
# ---------------------------------------------------------

class ToolContext:
    """Manages the state of URL discovery, fetches, and tools for a single agent session."""

    def __init__(self):
        self.discovered_urls: Set[str] = set()
        self.discovered_urls_ordered: List[str] = []
        self.fetched_urls: Set[str] = set()
        self.attempted_fetch_urls: Set[str] = set()
        self.url_metadata: Dict[str, Dict[str, Any]] = {}
        self._discovered_keys: Set[str] = set()
        self._fetched_keys: Set[str] = set()
        self._fetched_cache: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _is_ddg_challenge(status_code: int, body: str) -> bool:
        if status_code in (202, 403, 429):
            return True
        lowered = (body or "").lower()
        return (
            "bots use duckduckgo" in lowered
            or "anomalydetectionblock" in lowered
            or "complete the following challenge" in lowered
        )

    def _execute_duckduckgo_query(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """Executes search strictly against DuckDuckGo HTML & Lite endpoints."""
        hc = HttpClient(timeout=10)
        # Attempt DuckDuckGo HTML endpoint
        resp = hc.get("https://html.duckduckgo.com/html/", params={"q": query})
        if resp.status_code != 200:
            # Fallback to DuckDuckGo Lite endpoint
            lite_resp = hc.get("https://lite.duckduckgo.com/lite/", params={"q": query})
            if lite_resp.status_code == 200 and not self._is_ddg_challenge(lite_resp.status_code, lite_resp.text):
                resp = lite_resp
            elif self._is_ddg_challenge(resp.status_code, resp.text) or self._is_ddg_challenge(lite_resp.status_code, lite_resp.text):
                raise DuckDuckGoBlockedError(
                    f"DuckDuckGo returned HTTP {resp.status_code} (anti-bot verification challenge). Search is temporarily gated."
                )
            else:
                return []

        if self._is_ddg_challenge(resp.status_code, resp.text):
            raise DuckDuckGoBlockedError(
                "DuckDuckGo returned an anti-bot verification challenge. Search is temporarily gated."
            )

        soup = BeautifulSoup(resp.text, "html.parser")
        results: List[Dict[str, str]] = []
        seen_keys: Set[str] = set()

        # Parse all standard DuckDuckGo HTML items before ranking
        items = soup.find_all("div", class_="result")
        if items:
            for result in items:
                title_tag = result.find("a", class_="result__a")
                snippet_tag = result.find("a", class_="result__snippet")
                if not title_tag:
                    continue
                title = title_tag.get_text(strip=True)
                raw_href = title_tag.get("href", "")
                if "uddg=" in raw_href:
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_href).query)
                    if "uddg" in parsed:
                        raw_href = parsed["uddg"][0]
                url = normalize_url(raw_href)
                snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""

                # Result validation & deduplication
                if not url or not url.startswith(("http://", "https://")):
                    continue
                key = canonical_url_key(url)
                if "duckduckgo.com" in url or not key or key in seen_keys:
                    continue
                if not title:
                    continue

                seen_keys.add(key)
                results.append({"title": title, "url": url, "snippet": snippet})

        # Fallback to DuckDuckGo Lite table format if HTML items empty
        if not results:
            links = soup.find_all("a", class_="result-link")
            for link in links:
                title = link.get_text(strip=True)
                raw_href = link.get("href", "")
                if "uddg=" in raw_href:
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_href).query)
                    if "uddg" in parsed:
                        raw_href = parsed["uddg"][0]
                url = normalize_url(raw_href)

                if not url or not url.startswith(("http://", "https://")):
                    continue
                key = canonical_url_key(url)
                if "duckduckgo.com" in url or not key or key in seen_keys:
                    continue
                if not title:
                    continue

                seen_keys.add(key)
                snippet = ""
                tr = link.find_parent("tr")
                if tr:
                    next_tr = tr.find_next_sibling("tr")
                    if next_tr:
                        snippet = next_tr.get_text(strip=True)
                results.append({"title": title, "url": url, "snippet": snippet})

        ranked = rank_search_results(query, results)
        return ranked[:max_results]

    def _execute_ddgs_multi_fallback(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """Executes search via ddgs multi-engine fallback (no API key required)."""
        raw_items = DDGS(timeout=10).text(
            query,
            max_results=max(max_results, 8),
            backend="auto",
        )
        results: List[Dict[str, str]] = []
        seen_keys: Set[str] = set()

        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = normalize_url(str(item.get("href") or item.get("url") or ""))
            snippet = str(item.get("body") or item.get("snippet") or "").strip()

            if not url or not url.startswith(("http://", "https://")):
                continue
            url_l = url.lower()
            if any(ad in url_l for ad in ("duckduckgo.com", "bing.com/aclick", "googleadservices.com", "doubleclick.net", "adservice.google.")):
                continue
            key = canonical_url_key(url)
            if not key or key in seen_keys:
                continue
            if not title:
                continue

            seen_keys.add(key)
            results.append({"title": title, "url": url, "snippet": snippet})

        ranked = rank_search_results(query, results)
        return ranked[:max_results]

    def web_search(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Search the web for relevant information using DuckDuckGo first, with ddgs multi-engine fallback.
        
        If DuckDuckGo returns HTTP 202/anti-bot gate or 0 results, performs bounded query reformulation
        and automatically falls back to ddgs multi-engine backends (max 3 attempts total).
        
        Args:
            query: The search keywords or research question.
            max_results: Maximum number of search results to return (default: 5).
        """
        if not query or not query.strip():
            return {
                "success": False,
                "error": "Search query cannot be empty",
                "results": [],
            }

        max_results = min(max(1, int(max_results)), 10)
        query = query.strip()
        reformulations = generate_ddg_reformulations(query)

        structured_results: List[Dict[str, str]] = []
        effective_query = query
        attempts_used = 0
        ddg_blocked = False
        used_fallback = False

        try:
            for attempt, q_variant in enumerate(reformulations, 1):
                attempts_used = attempt
                effective_query = q_variant
                raw_results: List[Dict[str, str]] = []

                if not ddg_blocked:
                    try:
                        raw_results = self._execute_duckduckgo_query(q_variant, max_results=max_results)
                    except DuckDuckGoBlockedError:
                        ddg_blocked = True
                        raw_results = []

                if not raw_results:
                    try:
                        raw_results = self._execute_ddgs_multi_fallback(q_variant, max_results=max_results)
                        if raw_results:
                            used_fallback = True
                    except Exception:
                        raw_results = []

                if raw_results:
                    structured_results = raw_results
                    break

            for item in structured_results:
                url = item["url"]
                key = canonical_url_key(url)
                if key not in self._discovered_keys:
                    self._discovered_keys.add(key)
                    self.discovered_urls.add(url)
                    self.discovered_urls_ordered.append(url)
                self.url_metadata[url] = {
                    "title": item["title"],
                    "snippet": item["snippet"],
                }

            if structured_results:
                if used_fallback and ddg_blocked:
                    summary = (
                        f"DuckDuckGo was temporarily gated (HTTP 202); ddgs multi-engine fallback found "
                        f"{len(structured_results)} relevant results for '{effective_query}'."
                    )
                elif used_fallback:
                    summary = (
                        f"ddgs multi-engine fallback found {len(structured_results)} relevant results "
                        f"for '{effective_query}' (attempt {attempts_used}/3)."
                    )
                elif attempts_used > 1:
                    summary = f"DuckDuckGo found {len(structured_results)} results after reformulating to '{effective_query}' (attempt {attempts_used}/3)."
                else:
                    summary = f"DuckDuckGo found {len(structured_results)} relevant search results for '{query}'."

                return {
                    "success": True,
                    "query": query,
                    "effective_query": effective_query,
                    "attempts_used": attempts_used,
                    "used_fallback": used_fallback,
                    "count": len(structured_results),
                    "summary": summary,
                    "results": structured_results,
                }

            if ddg_blocked:
                return {
                    "success": False,
                    "blocked": True,
                    "query": query,
                    "error": "DuckDuckGo returned an anti-bot verification challenge and multi-engine fallback returned no usable results.",
                    "results": [],
                }

            return {
                "success": True,
                "query": query,
                "effective_query": effective_query,
                "attempts_used": attempts_used,
                "used_fallback": False,
                "count": 0,
                "summary": f"Web search returned 0 useful results after {attempts_used} attempts for '{query}'.",
                "results": [],
            }
        except Exception as e:
            return {
                "success": False,
                "query": query,
                "error": f"Web search execution failed: {str(e)}",
                "results": [],
            }

    def fetch_page(self, url: str) -> Dict[str, Any]:
        """Fetch and clean the contents of a webpage.
        
        Args:
            url: The HTTP or HTTPS URL to fetch.
        """
        if not url:
            return {"success": False, "error": "URL cannot be empty"}

        # Normalize URL to strip LLM artifacts like '[https://...]' or 's: [https://...]'
        url = normalize_url(url)
        is_valid, err = validate_url(url)
        if not is_valid:
            return {
                "success": False,
                "url": url,
                "error": f"URL validation failed: {err}",
            }

        self.attempted_fetch_urls.add(url)
        canon = canonical_url_key(url)
        if canon in self._fetched_cache:
            cached = dict(self._fetched_cache[canon])
            cached["deduplicated"] = True
            return cached

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36 ResearchAgent/1.0"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }

        try:
            with httpx.Client(
                timeout=settings.PAGE_FETCH_TIMEOUT,
                follow_redirects=True,
                headers=headers,
            ) as client:
                response = client.get(url)

            # Re-validate final URL after redirects to guard against redirect SSRF
            final_url = str(getattr(response, "url", "") or url)
            if final_url:
                redir_ok, redir_err = validate_url(final_url)
                if not redir_ok:
                    return {
                        "success": False,
                        "url": url,
                        "error": f"Redirect target blocked by URL validation: {redir_err}",
                    }

            if response.status_code >= 400:
                return {
                    "success": False,
                    "url": url,
                    "error": f"HTTP {response.status_code}: {response.reason_phrase}",
                }

            content_type = response.headers.get("content-type", "").lower()
            if "text/html" not in content_type and "text/plain" not in content_type:
                return {
                    "success": False,
                    "url": url,
                    "error": f"Unsupported content type: {content_type}",
                }

            raw_bytes = getattr(response, "content", None)
            if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > 2_000_000:
                return {
                    "success": False,
                    "url": url,
                    "error": "Page size exceeds 2 MB safety limit",
                }

            html = response.text
            soup = BeautifulSoup(html, "html.parser")

            # Extract title before decomposing
            page_title = soup.title.string.strip() if (soup.title and soup.title.string) else ""
            if not page_title and url in self.url_metadata:
                page_title = self.url_metadata[url].get("title", "")

            # Strip unnecessary noise elements
            for tag in soup([
                "script", "style", "nav", "footer", "header",
                "noscript", "aside", "form", "svg", "iframe", "button"
            ]):
                tag.decompose()

            # Clean and normalize readable text
            text_chunks = [s.strip() for s in soup.stripped_strings if len(s.strip()) > 0]
            clean_text = " ".join(text_chunks)
            clean_text = re.sub(r"\s+", " ", clean_text).strip()

            if not clean_text:
                return {
                    "success": False,
                    "url": url,
                    "error": "Extracted page content was empty or unreadable",
                }

            # Enforce max page characters budget
            truncated = False
            if len(clean_text) > settings.MAX_PAGE_CHARS:
                clean_text = clean_text[:settings.MAX_PAGE_CHARS] + "... [truncated for length]"
                truncated = True

            # Register as successfully fetched URL
            self.fetched_urls.add(url)
            self._fetched_keys.add(canon)
            self.url_metadata[url] = {
                "title": page_title or url,
                "content_preview": clean_text[:200],
            }

            result_payload = {
                "success": True,
                "url": url,
                "title": page_title,
                "content": clean_text,
                "length": len(clean_text),
                "truncated": truncated,
                "summary": f"Page fetched successfully ({len(clean_text)} chars): {page_title or url}",
            }
            self._fetched_cache[canon] = dict(result_payload)
            return result_payload

        except httpx.TimeoutException:
            return {
                "success": False,
                "url": url,
                "error": f"Page request timed out after {settings.PAGE_FETCH_TIMEOUT}s",
            }
        except httpx.ConnectError:
            return {
                "success": False,
                "url": url,
                "error": "Failed to connect to host (connection refused or DNS error)",
            }
        except httpx.HTTPError as e:
            return {
                "success": False,
                "url": url,
                "error": f"HTTP network error: {str(e)}",
            }
        except Exception as e:
            return {
                "success": False,
                "url": url,
                "error": f"Error processing page: {str(e)}",
            }

    def calculator(self, expression: str) -> Dict[str, Any]:
        """Perform arithmetic calculation safely.
        
        Args:
            expression: The arithmetic expression to evaluate, e.g. '25 * 4' or '(100 - 30) / 2'.
        """
        return safe_calculate(expression)


# ---------------------------------------------------------
# Tool Definitions for Ollama API
# ---------------------------------------------------------

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using DuckDuckGo to discover relevant URLs, titles, and snippets. Use this to find sources when answering external or current questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query keywords",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of search results to return (default: 5)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch and clean text content from a web URL discovered during web_search. Only pages fetched with this tool are eligible to be cited in the final answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full HTTP/HTTPS URL of the page to fetch and read",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Safely evaluate an arithmetic math expression (e.g. '25 * 4', '(100 + 50) / 2', '2 ** 8'). Supports +, -, *, /, //, %, **.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]
