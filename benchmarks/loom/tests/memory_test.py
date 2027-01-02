# MIT License
#
# Copyright (c) 2026 René-Jean Corneille
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The Loom adapter against a mocked Loom HTTP API: bodies, provenance, cleanup."""

import json
from collections.abc import Callable

import httpx
import pytest
from src.benchmark import LoomBenchmark
from src.memory import LoomMemory
from src.toolset import LoomSearchToolset

from amb.contracts import Session, Turn

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def _server_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The models compose gives the server, and no ambient endpoint or token."""
    monkeypatch.setenv("LOOM_LLM_PROVIDER", "openai")
    monkeypatch.setenv("LOOM_LLM_MODEL", "gpt-5-mini")
    monkeypatch.setenv("LOOM_EMBEDDING_MODEL", "text-embedding-3-small")
    for var in ("LOOM_BASE_URL", "LOOM_API_KEY", "LOOM_ORG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("src.memory.time.sleep", lambda _: None)


def _memory(
    handler: Handler, **params: object
) -> tuple[LoomMemory, list[httpx.Request]]:
    """A set-up adapter whose HTTP client answers from `handler`, and its request log."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    memory = LoomMemory(**params)
    memory.setup()
    memory.client = httpx.Client(
        base_url=memory.base_url,
        headers=memory._headers(),
        transport=httpx.MockTransport(record),
    )
    return memory, seen


def _session(n: int = 2, session_id: str = "session_1") -> Session:
    """A dated session of `n` turns between two people."""
    return Session(
        session_id=session_id,
        timestamp="1:56 pm on 8 May, 2023",
        turns=[
            Turn(
                turn_id=f"D1:{i}",
                speaker=("Caroline", "Melanie")[i % 2],
                text=f"turn {i}",
            )
            for i in range(n)
        ],
    )


def _ingested(request: httpx.Request) -> httpx.Response:
    """What `memory.set_from_messages` answers: keys written and the spend."""
    return httpx.Response(
        200,
        json={
            "written": [{"memory_key": "k1"}],
            "tokens_in": 100,
            "tokens_out": 20,
            "segments": 1,
        },
    )


def test_ingest_sends_one_session_to_set_from_messages() -> None:
    """A session is one extraction call in the conversation's own namespace."""
    memory, seen = _memory(_ingested)
    memory.ingest_session("conv-26", _session())
    assert [r.url.path for r in seen] == ["/v1/memory.set_from_messages"]
    body = json.loads(seen[0].content)
    assert body["org"] == "dev"
    assert body["namespace"] == "amb-conv-26"
    assert body["agent"] == "amb"
    assert body["session_id"] == "session_1"
    assert body["observation_date"] == "2023-05-08"
    assert body["messages"][0] == {
        "role": "user",
        "content": "Caroline: turn 0",
        "name": "Caroline",
    }
    assert "Authorization" not in seen[0].headers


def test_ingest_books_the_spend_the_server_reports() -> None:
    """tokens_in/tokens_out/segments land in the counters the tracker reads."""
    memory, _ = _memory(_ingested)
    memory.ingest_session("c1", _session())
    memory.ingest_session("c1", _session(session_id="session_2"))
    usage = memory.usage_counters()
    assert usage["llm_input_tokens"] == 200
    assert usage["llm_output_tokens"] == 40
    assert usage["llm_calls"] == 2
    assert memory.stats()["memories_written"] == 2


def test_long_session_is_split_at_the_message_cap() -> None:
    """More than 400 turns go in several calls under the same session id."""
    memory, seen = _memory(_ingested)
    memory.ingest_session("c1", _session(n=401))
    bodies = [json.loads(r.content) for r in seen]
    assert [len(b["messages"]) for b in bodies] == [400, 1]
    assert {b["session_id"] for b in bodies} == {"session_1"}


def test_empty_session_sends_nothing() -> None:
    """No turns, no call."""
    memory, seen = _memory(_ingested)
    memory.ingest_session("c1", Session(session_id="s0"))
    assert seen == []


def test_search_maps_hits_with_session_provenance() -> None:
    """Hits keep Loom's rank order, cite their session, and lead with their dates."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "memory_key": "k1",
                        "content_excerpt": "Caroline went to a support group",
                        "rank_score": 0.031,
                        "similarity": 0.8,
                        "temporal_anchor": "2023-05-07T00:00:00",
                        "valid_at": "2023-05-08T13:56:00",
                        "session_id": "session_1",
                    },
                    {
                        "memory_key": "k2",
                        "content_excerpt": "a period digest",
                        "rank_score": 0.02,
                        "similarity": 0.5,
                        "session_id": "",
                    },
                ],
                "embedding_model": "text-embedding-3-small",
            },
        )

    memory, seen = _memory(handler)
    hits = memory.search("conv-26", "When did Caroline go to the support group?", k=5)
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/memory.search"
    assert body["namespace"] == "amb-conv-26"
    assert body["namespace_scope"] == "this"
    assert body["top_k"] == 5
    assert body["auto_touch"] is False
    assert body["agent"] == "*"
    assert "search_mode" not in body
    assert (
        hits[0].content
        == "[2023-05-07, said on 2023-05-08] Caroline went to a support group"
    )
    assert hits[0].session_ids == ["session_1"]
    assert hits[0].score == pytest.approx(0.031)
    assert hits[1].session_ids == []
    assert hits[1].content == "a period digest"


def test_search_mode_param_is_sent() -> None:
    """--param search_mode=... pins Loom's fusion mode."""
    memory, seen = _memory(
        lambda r: httpx.Response(200, json={"results": []}), search_mode="hybrid"
    )
    assert memory.search("c1", "anything") == []
    assert json.loads(seen[0].content)["search_mode"] == "hybrid"


def test_blank_query_makes_no_call() -> None:
    """A blank query returns nothing without asking the server."""
    memory, seen = _memory(lambda r: httpx.Response(200, json={"results": []}))
    assert memory.search("c1", "   ") == []
    assert seen == []


def test_server_errors_are_retried_then_succeed() -> None:
    """A 5xx or a dropped connection is retried; the answer after it is used."""
    answers = iter([httpx.Response(503), httpx.Response(200, json={"results": []})])
    memory, seen = _memory(lambda r: next(answers))
    assert memory.search("c1", "q") == []
    assert len(seen) == 2


def test_client_errors_raise_at_once() -> None:
    """A 4xx is the request's fault: no retry."""
    memory, seen = _memory(lambda r: httpx.Response(422, json={"detail": "bad"}))
    with pytest.raises(httpx.HTTPStatusError):
        memory.search("c1", "q")
    assert len(seen) == 1


def test_teardown_erases_only_this_namespace() -> None:
    """Teardown asks erasure.request for the one namespace this instance used."""
    memory, seen = _memory(_ingested)
    memory.ingest_session("conv-26", _session())
    memory.teardown()
    body = json.loads(seen[-1].content)
    assert seen[-1].url.path == "/v1/erasure.request"
    assert body["scope_type"] == "namespace_list"
    assert json.loads(body["scope_value"]) == {"namespaces": ["amb-conv-26"]}
    assert body["external"] is False


def test_teardown_survives_a_failed_erasure() -> None:
    """A refused erasure is logged, never raised into a scored run."""
    memory, _ = _memory(lambda r: httpx.Response(403, json={"detail": "no"}))
    memory._conversation_id = "c1"
    memory.teardown()


def test_token_is_sent_as_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    """LOOM_API_KEY becomes the Authorization header."""
    monkeypatch.setenv("LOOM_API_KEY", "secret-token")
    memory, seen = _memory(lambda r: httpx.Response(200, json={"results": []}))
    memory.search("c1", "q")
    assert seen[0].headers["Authorization"] == "Bearer secret-token"


def test_endpoint_and_org_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LOOM_BASE_URL and LOOM_ORG say where the server is and which org to use."""
    monkeypatch.setenv("LOOM_BASE_URL", "http://loom:7777/")
    monkeypatch.setenv("LOOM_ORG", "acme")
    memory = LoomMemory()
    assert memory.base_url == "http://loom:7777"
    assert memory.org == "acme"


def test_models_are_the_servers() -> None:
    """The run records the models compose gave the server."""
    assert LoomMemory().models() == {
        "ingestion_model": "openai:gpt-5-mini",
        "embedding_model": "openai:text-embedding-3-small",
    }


def test_llm_the_server_does_not_run_is_refused() -> None:
    """An --llm that disagrees with the server's configuration fails fast."""
    with pytest.raises(ValueError, match="not anthropic:claude-haiku-5-5"):
        LoomMemory(model="anthropic:claude-haiku-5-5")


def test_version_is_the_servers_release() -> None:
    """The version comes from the server card, not from a client package."""
    memory, seen = _memory(lambda r: httpx.Response(200, json={"version": "1.5.0"}))
    assert memory.version() == "1.5.0"
    assert seen[0].url.path == "/mcp/server-card"


def test_long_conversation_ids_fit_the_namespace_limit() -> None:
    """Namespaces stay within Loom's 128 characters and a safe alphabet."""
    memory, seen = _memory(lambda r: httpx.Response(200, json={"results": []}))
    memory.search("Some Conversation/" + "x" * 300, "q")
    namespace = json.loads(seen[0].content)["namespace"]
    assert len(namespace) <= 128
    assert namespace.startswith("amb-some-conversation-x")


def test_benchmark_wires_the_toolset_and_tracker() -> None:
    """The entry point's Benchmark builds the Loom memory and its search tool."""
    benchmark = LoomBenchmark()
    system = benchmark.create_system()
    assert isinstance(system, LoomMemory)
    toolset = benchmark.create_search_toolset(system, "c1", k=3)
    assert isinstance(toolset, LoomSearchToolset)
