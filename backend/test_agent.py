import asyncio
import json
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from main import app
from agent import CustomReActAgent, needs_multi_source_research, _extract_tool_arg
from tools import ToolContext
from models import AgentEvent

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "ollama_model" in data
    assert data["ollama_connected"] is True

def test_research_endpoint_empty_query():
    response = client.post("/api/research", json={"question": "   "})
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]

def test_citation_filtering_logic():
    agent = CustomReActAgent()
    valid_urls = {
        "https://example.com/ai-report",
        "https://harvard.edu/paper",
    }
    
    text_with_mixed_urls = """
    Based on findings in [1] https://example.com/ai-report and [2] https://harvard.edu/paper,
    we can see progress. A hallucinated source was https://fake-news.com/fake.
    """
    
    citations = agent._extract_citations_from_text(text_with_mixed_urls, valid_urls)
    # Only valid fetched URLs should be extracted
    assert "https://example.com/ai-report" in citations
    assert "https://harvard.edu/paper" in citations
    assert "https://fake-news.com/fake" not in citations

def test_tool_failure_recovery_in_context():
    ctx = ToolContext()
    # Malformed URL should not throw unhandled exception
    res = ctx.fetch_page("not-a-valid-url")
    assert res["success"] is False
    assert "error" in res

    # Private IP address blocked by SSRF
    res_ssrf = ctx.fetch_page("http://192.168.1.100")
    assert res_ssrf["success"] is False
    assert "forbidden" in res_ssrf["error"]

    # Calculator invalid syntax
    res_calc = ctx.calculator("10 / * 5")
    assert res_calc["success"] is False
    assert "error" in res_calc

def test_max_steps_attribute():
    agent = CustomReActAgent()
    assert agent.max_steps == 8

def test_agent_event_serialization():
    event = AgentEvent(
        type="tool_call",
        step=2,
        tool="calculator",
        arguments={"expression": "25 * 4"},
        message="Evaluating math expression"
    )
    json_str = event.model_dump_json()
    parsed = json.loads(json_str)
    assert parsed["type"] == "tool_call"
    assert parsed["step"] == 2
    assert parsed["tool"] == "calculator"
    assert parsed["arguments"]["expression"] == "25 * 4"


def test_needs_multi_source_research():
    assert needs_multi_source_research("What are the latest developments in AI coding agents?") is True
    assert needs_multi_source_research("Example latest bike models 2024") is True
    assert needs_multi_source_research("What is 25 multiplied by 4?") is False
    assert needs_multi_source_research("25 * 4") is False


def test_enforce_strict_citations_in_answer_strips_unfetched():
    agent = CustomReActAgent()
    fetched = {"https://official.example.org/2024-release"}
    raw_answer = (
        "According to https://official.example.org/2024-release and https://hallucinated.example.com/fake, "
        "the update launched in 2024.\n\n"
        "Sources & Citations:\n"
        "[1] https://hallucinated.example.com/fake\n"
        "[2] https://official.example.org/2024-release\n"
    )
    cleaned_answer, citations = agent._enforce_strict_citations_in_answer(raw_answer, fetched)
    assert citations == ["https://official.example.org/2024-release"]
    assert "https://hallucinated.example.com/fake" not in cleaned_answer
    assert "[1] https://official.example.org/2024-release" in cleaned_answer


def test_pick_next_unfetched_url_prefers_different_domain():
    agent = CustomReActAgent()
    ctx = ToolContext()
    ctx.discovered_urls_ordered = [
        "https://example.com/page1",
        "https://example.com/page2",
        "https://independent.org/report",
    ]
    ctx.discovered_urls = set(ctx.discovered_urls_ordered)
    ctx.fetched_urls.add("https://example.com/page1")
    ctx._fetched_keys.add("https://example.com/page1")

    next_url = agent._pick_next_unfetched_url(ctx, prefer_different_domain=True)
    assert next_url == "https://independent.org/report"


def test_multi_source_react_loop_prompts_second_fetch():
    agent = CustomReActAgent()

    ddg_results = [
        {"title": "Official 2024 Launch Announcement", "url": "https://official.example.com/2024-launch", "snippet": "New model launched in 2024."},
        {"title": "2024 Full Lineup Overview", "url": "https://news.example.org/2024-lineup", "snippet": "Lineup includes continuing models."},
    ]

    def fake_ddg(self, query, max_results=5):
        return ddg_results

    class FakeResp:
        def __init__(self, url, text):
            self.url = url
            self.status_code = 200
            self.reason_phrase = "OK"
            self.headers = {"content-type": "text/html"}
            self.content = text.encode("utf-8")
            self.text = text

    def fake_get(self_client, url, *args, **kwargs):
        if "official.example.com" in url:
            return FakeResp(url, "<html><title>Official Launch</title><body><p>Alpha 450 launched in July 2024.</p></body></html>")
        return FakeResp(url, "<html><title>Lineup News</title><body><p>Beta 350 continued in the 2024 lineup alongside Alpha 450.</p></body></html>")

    llm_responses = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "Example latest models 2024"}}}]}},
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "fetch_page", "arguments": {"url": "https://official.example.com/2024-launch"}}}]}},
        {"message": {"role": "assistant", "content": "Premature single-source summary."}},
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "fetch_page", "arguments": {"url": "https://news.example.org/2024-lineup"}}}]}},
        {"message": {"role": "assistant", "content": "Alpha 450 launched in July 2024 while Beta 350 continued in the lineup.\n\nSources & Citations:\n[1] https://official.example.com/2024-launch\n[2] https://news.example.org/2024-lineup"}},
    ]

    async def collect():
        events = []
        with patch.object(ToolContext, "_execute_duckduckgo_query", fake_ddg), \
             patch("tools.httpx.Client.get", fake_get), \
             patch.object(agent.client, "chat", side_effect=llm_responses):
            async for ev in agent.run("Example latest models 2024"):
                events.append(ev)
        return events

    events = asyncio.run(collect())
    final_events = [e for e in events if e.type == "final"]
    assert len(final_events) == 1
    final_ev = final_events[0]
    assert len(final_ev.fetched_urls) == 2
    assert set(final_ev.citations) == {
        "https://official.example.com/2024-launch",
        "https://news.example.org/2024-lineup",
    }
    assert any("Checking another source" in (e.message or "") for e in events)


def test_max_steps_8_enforced_with_synthesis():
    agent = CustomReActAgent()
    calc_call = {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "2 + 2"}}}]}}
    synth_reply = {"message": {"role": "assistant", "content": "Synthesized answer after reaching budget: 4."}}

    async def collect():
        events = []
        with patch.object(agent.client, "chat", side_effect=[calc_call] * 8 + [synth_reply]):
            async for ev in agent.run("Repeat math 2 + 2"):
                events.append(ev)
        return events

    events = asyncio.run(collect())
    final_ev = next(e for e in events if e.type == "final")
    assert final_ev.step == 8
    assert "Synthesized answer" in (final_ev.final_answer or "")
    assert any("Research budget reached" in (e.message or "") for e in events)


def test_extract_tool_arg_handles_alternate_keys():
    assert _extract_tool_arg({"s": "https://www.nature.com/subjects/kidney-diseases"}, ("url", "s")) == "https://www.nature.com/subjects/kidney-diseases"
    assert _extract_tool_arg({"target_url": "https://example.org/test"}, ("url", "s")) == "https://example.org/test"
    assert _extract_tool_arg({"query": "latest kidney diseases"}, ("query", "q")) == "latest kidney diseases"


def test_search_blocked_stops_without_hallucinated_answer():
    agent = CustomReActAgent()
    llm_responses = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "causes of kidney failure"}}}]}},
    ]

    async def collect():
        events = []
        with patch.object(
            ToolContext,
            "web_search",
            return_value={
                "success": False,
                "blocked": True,
                "query": "causes of kidney failure",
                "error": "DuckDuckGo returned HTTP 202 (anti-bot verification challenge). Search is temporarily gated.",
                "results": [],
            },
        ), patch.object(agent.client, "chat", side_effect=llm_responses):
            async for ev in agent.run("what are the causes of kidney failure"):
                events.append(ev)
        return events

    events = asyncio.run(collect())
    error_events = [e for e in events if e.type == "error"]
    final_events = [e for e in events if e.type == "final"]
    assert len(error_events) == 1
    assert len(final_events) == 1
    assert final_events[0].citations == []
    assert final_events[0].fetched_urls == []
    assert "anti-bot verification challenge" in (final_events[0].final_answer or "")


def test_sse_research_endpoint_streams_events():
    llm_responses = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "25 * 4"}}}]}},
        {"message": {"role": "assistant", "content": "The result of 25 multiplied by 4 is 100."}},
    ]
    with patch("agent.ollama.Client.chat", side_effect=llm_responses):
        with client.stream("POST", "/api/research", json={"question": "What is 25 multiplied by 4?"}) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")
            parsed_events = []
            for line in response.iter_lines():
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))

    event_types = [e["type"] for e in parsed_events]
    assert "step" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "final" in event_types
    assert "done" in event_types
    final_ev = next(e for e in parsed_events if e["type"] == "final")
    assert "100" in final_ev["final_answer"]
    assert final_ev["citations"] == []
