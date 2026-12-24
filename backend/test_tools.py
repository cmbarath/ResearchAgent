from unittest.mock import patch
import pytest
from tools import (
    safe_calculate,
    validate_url,
    normalize_url,
    canonical_url_key,
    generate_ddg_reformulations,
    rank_search_results,
    DuckDuckGoBlockedError,
    ToolContext,
)

def test_safe_calculate_basic_operations():
    # Addition, multiplication, parenthesis
    res = safe_calculate("25 * 4")
    assert res["success"] is True
    assert res["result"] == 100

    res = safe_calculate("(100 - 25) / 5")
    assert res["success"] is True
    assert res["result"] == 15

    res = safe_calculate("2 ** 8")
    assert res["success"] is True
    assert res["result"] == 256

    res = safe_calculate("-10 + 5")
    assert res["success"] is True
    assert res["result"] == -5

def test_safe_calculate_division_by_zero():
    res = safe_calculate("10 / 0")
    assert res["success"] is False
    assert "Division by zero" in res["error"]

def test_safe_calculate_blocks_unsafe_code():
    # Prevent arbitrary code execution, import, functions, variables
    res = safe_calculate("__import__('os').system('dir')")
    assert res["success"] is False
    assert "Invalid arithmetic expression" in res["error"]

    res = safe_calculate("eval('2+2')")
    assert res["success"] is False

    res = safe_calculate("open('secret.txt')")
    assert res["success"] is False

    res = safe_calculate("x + 5")
    assert res["success"] is False

def test_safe_calculate_power_limit():
    # Exponential bomb protection
    res = safe_calculate("2 ** 999999999")
    assert res["success"] is False
    assert "Exponent too large" in res["error"] or "overflow" in res["error"].lower()

def test_normalize_url():
    # Correct handling of raw, bracketed, or prefixed URLs from LLMs
    assert normalize_url("https://example.com") == "https://example.com"
    assert normalize_url("[https://example.com]") == "https://example.com"
    assert normalize_url("s: [https://example.com]") == "https://example.com"
    assert normalize_url("url: https://example.com/page?a=1") == "https://example.com/page?a=1"
    assert normalize_url("Source: <https://example.com/test>") == "https://example.com/test"
    assert normalize_url("   ") == ""

def test_validate_url_valid_and_invalid():
    # Valid URLs
    ok, err = validate_url("https://www.google.com")
    assert ok is True
    assert err is None

    ok, err = validate_url("http://example.org/article?id=123")
    assert ok is True
    assert err is None

    # Invalid schemes
    ok, err = validate_url("file:///etc/passwd")
    assert ok is False
    assert "Only HTTP and HTTPS" in err

    ok, err = validate_url("javascript:alert(1)")
    assert ok is False

    # SSRF: localhost and private IPs
    ok, err = validate_url("http://localhost:8000")
    assert ok is False
    assert "forbidden" in err

    ok, err = validate_url("http://127.0.0.1:11434/api/generate")
    assert ok is False
    assert "forbidden" in err

    ok, err = validate_url("http://192.168.1.1/admin")
    assert ok is False
    assert "forbidden" in err

    ok, err = validate_url("http://10.0.0.1")
    assert ok is False
    assert "forbidden" in err

def test_generate_ddg_reformulations():
    refs = generate_ddg_reformulations("What are the recent developments in LLM?")
    assert len(refs) <= 3
    assert refs[0] == "What are the recent developments in LLM?"
    # Should include conversational-stripped and expanded variants
    assert any("large language models" in r.lower() or "llm" in r.lower() for r in refs)

    bool_refs = generate_ddg_reformulations('"latest kidney diseases" OR "recent kidney diseases"')
    assert "latest kidney diseases" in bool_refs

def test_tool_context_calculator():
    ctx = ToolContext()
    res = ctx.calculator("50 + 50")
    assert res["success"] is True
    assert res["result"] == 100

def test_tool_context_fetch_page_validation():
    ctx = ToolContext()
    res = ctx.fetch_page("http://localhost:9999")
    assert res["success"] is False
    assert "forbidden" in res["error"]

def test_tool_context_discovered_and_fetched_tracking():
    ctx = ToolContext()
    ctx.discovered_urls.add("https://example.com/test")
    assert "https://example.com/test" in ctx.discovered_urls
    assert "https://example.com/test" not in ctx.fetched_urls

def test_canonical_url_key_deduplication():
    k1 = canonical_url_key("https://Example.com/news/2024/?utm_source=ddg#top")
    k2 = canonical_url_key("https://example.com/news/2024")
    assert k1 == k2 == "https://example.com/news/2024"


def test_rank_search_results_prioritizes_authoritative_sources():
    results = [
        {"title": "Forum discussion on bikes", "url": "https://www.quora.com/bikes-2024", "snippet": "user post"},
        {"title": "2024 Product Lineup", "url": "https://blog.randomagg.com/lineup", "snippet": "overview"},
        {"title": "Official 2024 Press Release", "url": "https://www.acmevehicles.com/press/2024-launch", "snippet": "official 2024 models"},
    ]
    ranked = rank_search_results("Acme Vehicles latest models 2024", results)
    assert ranked[0]["url"] == "https://www.acmevehicles.com/press/2024-launch"
    assert ranked[-1]["url"] == "https://www.quora.com/bikes-2024"


def test_web_search_parses_ddg_html_and_unwraps_uddg():
    html_body = """
    <html><body>
      <div class="result">
        <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F">Python Docs</a>
        <a class="result__snippet">Official Python 3 documentation.</a>
      </div>
      <div class="result">
        <a class="result__a" href="https://docs.python.org/3/?utm_source=test">Duplicate Python Docs</a>
        <a class="result__snippet">Duplicate entry should be deduplicated.</a>
      </div>
    </body></html>
    """

    class FakeDDGResp:
        status_code = 200
        text = html_body

    ctx = ToolContext()
    with patch("tools.HttpClient.get", return_value=FakeDDGResp()):
        res = ctx.web_search("python documentation", max_results=5)

    assert res["success"] is True
    assert res["count"] == 1
    assert res["results"][0]["url"] == "https://docs.python.org/3/"
    assert "https://docs.python.org/3/" in ctx.discovered_urls


def test_web_search_parses_ddg_lite_fallback():
    lite_html = """
    <html><body><table>
      <tr><td><a class="result-link" href="https://arxiv.org/abs/2501.00001">Research Paper</a></td></tr>
      <tr><td>Recent paper on reasoning models.</td></tr>
    </table></body></html>
    """

    class Resp500:
        status_code = 500
        text = ""

    class RespLite:
        status_code = 200
        text = lite_html

    ctx = ToolContext()
    with patch("tools.HttpClient.get", side_effect=[Resp500(), RespLite()]):
        res = ctx.web_search("reasoning models", max_results=5)

    assert res["success"] is True
    assert res["count"] == 1
    assert res["results"][0]["url"] == "https://arxiv.org/abs/2501.00001"


def test_web_search_reformulates_up_to_3_attempts():
    ctx = ToolContext()
    calls = []

    def fake_exec(q, max_results=5):
        calls.append(q)
        if len(calls) == 1:
            return []
        return [{"title": "LLM Advances", "url": "https://arxiv.org/abs/2501.12345", "snippet": "Overview"}]

    with patch.object(ctx, "_execute_duckduckgo_query", side_effect=fake_exec), \
         patch.object(ctx, "_execute_ddgs_multi_fallback", return_value=[]):
        res = ctx.web_search("What are the recent developments in LLM?")

    assert res["success"] is True
    assert res["attempts_used"] == 2
    assert len(calls) == 2


def test_web_search_falls_back_to_ddgs_when_ddg_blocked():
    ctx = ToolContext()
    fallback_items = [
        {"title": "Kidney Disease Research", "url": "https://www.nature.com/subjects/kidney-diseases", "snippet": "Latest research."}
    ]
    with patch.object(ctx, "_execute_duckduckgo_query", side_effect=DuckDuckGoBlockedError("HTTP 202 challenge")), \
         patch.object(ctx, "_execute_ddgs_multi_fallback", return_value=fallback_items):
        res = ctx.web_search("latest kidney diseases")
    assert res["success"] is True
    assert res["used_fallback"] is True
    assert res["count"] == 1
    assert "https://www.nature.com/subjects/kidney-diseases" in ctx.discovered_urls


def test_web_search_handles_ddg_block_gracefully():
    ctx = ToolContext()
    with patch.object(ctx, "_execute_duckduckgo_query", side_effect=DuckDuckGoBlockedError("HTTP 202 challenge")), \
         patch.object(ctx, "_execute_ddgs_multi_fallback", return_value=[]):
        res = ctx.web_search("recent developments in LLM")
    assert res["success"] is False
    assert res["blocked"] is True
    assert res["results"] == []


def test_ddgs_fallback_filters_ad_click_urls():
    ctx = ToolContext()
    raw_ddgs = [
        {"title": "Sponsored Ad", "href": "https://www.bing.com/aclick?ld=xyz", "body": "Ad"},
        {"title": "Nature Kidney Research", "href": "https://www.nature.com/subjects/kidney-diseases", "body": "Research"},
    ]
    with patch("tools.DDGS") as mock_ddgs_cls:
        mock_ddgs_cls.return_value.text.return_value = raw_ddgs
        filtered = ctx._execute_ddgs_multi_fallback("latest kidney diseases", max_results=5)
    assert len(filtered) == 1
    assert filtered[0]["url"] == "https://www.nature.com/subjects/kidney-diseases"


def test_fetch_page_deduplicates_and_blocks_redirect_ssrf():
    class FakePageResp:
        def __init__(self, url, text):
            self.url = url
            self.status_code = 200
            self.reason_phrase = "OK"
            self.headers = {"content-type": "text/html"}
            self.content = text.encode("utf-8")
            self.text = text

    ctx = ToolContext()
    with patch("tools.httpx.Client.get", return_value=FakePageResp("https://example.org/news", "<html><title>News</title><body><p>Verified article text.</p></body></html>")):
        r1 = ctx.fetch_page("https://example.org/news/")
        r2 = ctx.fetch_page("https://example.org/news?utm_source=ddg")

    assert r1["success"] is True
    assert r2["success"] is True
    assert r2.get("deduplicated") is True
    assert len(ctx.fetched_urls) == 1

    with patch("tools.httpx.Client.get", return_value=FakePageResp("http://127.0.0.1/admin", "<html><body>secret</body></html>")):
        r_redir = ctx.fetch_page("https://open-redirect.example.org/go")

    assert r_redir["success"] is False
    assert "Redirect target blocked" in r_redir["error"]


@pytest.mark.live
def test_duckduckgo_web_search_live():
    ctx = ToolContext()
    res = ctx.web_search("What are the recent developments in LLM?", max_results=3)
    assert res["success"] is True
    assert res["count"] > 0
    assert len(res["results"]) > 0
    first = res["results"][0]
    assert "title" in first and first["title"]
    assert "url" in first and first["url"].startswith("http")
    assert "duckduckgo.com" not in first["url"]
