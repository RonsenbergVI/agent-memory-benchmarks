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

"""ClickHouse Loom (ClickHouse/loom) — memory, code and docs on one server.

Needs a running Loom server (docker-compose.yaml here), named by
LOOM_BASE_URL, with LOOM_API_KEY as its bearer token when the server
requires one. The adapter talks to Loom's HTTP API (``POST /v1/<op>``)
directly: every op takes a JSON body and answers one.

Ingestion is Loom's own: ``memory.set_from_messages`` hands the server a
session's turns and its LLM extracts the facts, so the models are the
*server's* configuration (set by compose), reported from the same
environment rather than pinned here.

Each conversation is a Loom *namespace*, named on every write and read
(``namespace_scope="this"``), so recall cannot cross conversations by
construction. Teardown erases that one namespace through
``erasure.request``, safe beside the conversations running under
``--workers N``.
"""

import json
import os
import re
import time
from datetime import datetime
from typing import Any, ClassVar

import httpx

from amb.base import Memory
from amb.constants import TOKEN_TRACKING_KEYS
from amb.contracts import MemoryHit, Session
from amb.logs import logger

DEFAULT_BASE_URL = "http://localhost:7777"
# a single-user server's org; LOOM_ORG names another
DEFAULT_ORG = "dev"
AGENT = "amb"
REQUESTER = "amb@loom.local"
# memory.set_from_messages takes at most 400 messages per call
MAX_MESSAGES = 400
# the server's namespace limit, and the speaker name limit on a message
MAX_NAMESPACE = 128
MAX_NAME = 80
RETRIES = 4


def _namespace(conversation_id: str) -> str:
    """The namespace this conversation's memories live in, and only this one's."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", conversation_id.lower()).strip("-")
    return f"amb-{slug}"[:MAX_NAMESPACE]


def _content(hit: dict) -> str:
    """The hit's text, led by its dates as Loom's own LoCoMo harness reads them.

    The event date (`temporal_anchor`) leads; the date it was said
    (`valid_at`) rides along only when it differs, so "when did X happen?"
    is not answered with the day X was discussed.
    """
    text = str(hit.get("content_excerpt") or "")
    event = str(hit.get("temporal_anchor") or "")[:10]
    said = str(hit.get("valid_at") or "")[:10]
    if event and said and event != said:
        return f"[{event}, said on {said}] {text}"
    if event or said:
        return f"[{event or said}] {text}"
    return text


class LoomMemory(Memory):
    """ClickHouse Loom: server-side extraction, searched per namespace."""

    name: ClassVar[str] = "loom"
    description: ClassVar[str] = "ClickHouse Loom — memory, code and docs on one server"
    # `set_from_messages` reports the extraction spend, the expensive half;
    # embedding calls stay inside the server and are not reported
    usage_coverage: ClassVar[str] = "partial"
    # the server's own providers; what it runs is compose's, checked below
    llm_providers: ClassVar[tuple[str, ...]] = ("openai", "anthropic")
    embedding_providers: ClassVar[tuple[str, ...]] = ("openai",)

    def __init__(
        self,
        model: str | None = None,
        embedding_model: str | None = None,
        base_url: str | None = None,
        search_mode: str | None = None,
        timeout: float | str = 300.0,
        **params: object,
    ) -> None:
        """Point the adapter at a Loom server and pin how it searches.

        Raises:
            ValueError: when --llm/--embedding name a model the server was
                not started with — the server is configured by compose, and
                a run must never record a model it did not use.
        """
        super().__init__(**params)
        self.base_url = (
            base_url or os.environ.get("LOOM_BASE_URL", DEFAULT_BASE_URL)
        ).rstrip("/")
        self.org = os.environ.get("LOOM_ORG", DEFAULT_ORG)
        # unset: the server's default fusion (rrf)
        self.search_mode = search_mode or None
        # --param values arrive as strings
        self.timeout = float(timeout)
        # Read here, not in setup(): the Runner asks a probe instance for
        # models()/version() without calling setup(). Compose sets these
        # alongside the ones it gives the server.
        provider = os.environ.get("LOOM_LLM_PROVIDER", "openai")
        llm = os.environ.get("LOOM_LLM_MODEL")
        embedder = os.environ.get("LOOM_EMBEDDING_MODEL")
        self.model = f"{provider}:{llm}" if llm else None
        self.embedding_model = f"openai:{embedder}" if embedder else None
        for kind, asked, served, var in (
            ("llm", model, self.model, "LOOM_LLM_PROVIDER/LOOM_LLM_MODEL"),
            (
                "embedding",
                embedding_model,
                self.embedding_model,
                "LOOM_EMBEDDING_MODEL",
            ),
        ):
            if asked is None:
                continue
            self.model_name(asked, kind)
            if asked != served:
                raise ValueError(
                    f"loom's server runs {served or 'nothing'} as its "
                    f"{kind}, not {asked}: set {var} for its compose stack"
                )
        self._conversation_id: str | None = None
        self._sessions = 0
        self._written = 0
        # server-reported spend, read by TiktokenUsageTracker
        self._usage: dict[str, int] = dict.fromkeys(TOKEN_TRACKING_KEYS, 0)

    def _headers(self) -> dict[str, str]:
        """JSON, plus the bearer token when one is set."""
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get("LOOM_API_KEY"):
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def usage_counters(self) -> dict:
        """The spend loom reported for this instance so far (copy)."""
        return dict(self._usage)

    def version(self) -> str | None:
        """The server's release, from its MCP server card — the server is the system.

        Builds its own client when there is none: the Runner probes this
        before `setup()`.
        """
        client = getattr(self, "client", None)
        try:
            if client is None:
                with httpx.Client(base_url=self.base_url, timeout=10.0) as probe:
                    response = probe.get("/mcp/server-card")
            else:
                response = client.get("/mcp/server-card")
            response.raise_for_status()
            version = response.json().get("version")
        except (httpx.HTTPError, ValueError):
            return None
        return str(version) if version else None

    def setup(self) -> None:
        """Open the HTTP client."""
        self.client = httpx.Client(
            base_url=self.base_url, headers=self._headers(), timeout=self.timeout
        )

    def _post(self, op: str, body: dict) -> dict:
        """POST one op, retrying transport errors and 5xx with backoff.

        A 4xx is the request's fault and raises at once, as does a 5xx on
        the last attempt (`raise_for_status`).

        Raises:
            httpx.TransportError: when the server is still unreachable
                after the last attempt.
        """
        attempt = 0
        while True:
            try:
                response = self.client.post(f"/v1/{op}", json=body)
            except httpx.TransportError:
                if attempt == RETRIES - 1:
                    raise
            else:
                if response.status_code < 500 or attempt == RETRIES - 1:
                    response.raise_for_status()
                    return response.json()
            time.sleep(0.5 * 2**attempt)
            attempt += 1

    def _identity(self, conversation_id: str) -> dict[str, str]:
        """The identity fields every op for this conversation carries."""
        self._conversation_id = conversation_id
        return {
            "org": self.org,
            "namespace": _namespace(conversation_id),
            "agent": AGENT,
        }

    def _count_reported_usage(self, response: dict) -> None:
        """Book what the server said one extraction cost.

        Billed from the usage loom reports on the response, not estimated.
        """
        self._usage["llm_calls"] += int(response.get("segments") or 0)
        self._usage["llm_input_tokens"] += int(response.get("tokens_in") or 0)
        self._usage["llm_output_tokens"] += int(response.get("tokens_out") or 0)

    def ingest_session(self, conversation_id: str, session: Session) -> None:
        """Send the session's turns to `memory.set_from_messages`; the server extracts.

        Both speakers are people, so every turn is a `user` message carrying
        its speaker as `name` and in the text. The session's date anchors
        relative time ("yesterday") in the extracted facts.
        """
        if not session.turns:
            return
        messages = [
            {
                "role": "user",
                "content": f"{turn.speaker}: {turn.text}",
                "name": turn.speaker[:MAX_NAME],
            }
            for turn in session.turns
        ]
        body: dict[str, Any] = {
            **self._identity(conversation_id),
            # a hit names this back, which is the provenance channel
            "session_id": session.session_id,
        }
        when: datetime | None = session.time()
        if when is not None:
            body["observation_date"] = when.date().isoformat()
        for start in range(0, len(messages), MAX_MESSAGES):
            response = self._post(
                "memory.set_from_messages",
                {**body, "messages": messages[start : start + MAX_MESSAGES]},
            )
            self._count_reported_usage(response)
            self._written += len(response.get("written") or [])
        self._sessions += 1

    def search(self, conversation_id: str, query: str, k: int = 10) -> list[MemoryHit]:
        """Return up to k memories from this conversation's namespace.

        The question travels verbatim. `auto_touch` is off: an evaluation
        read must not feed Loom's recall-usage signal back into ranking.

        Raises:
            httpx.HTTPError: when the server refuses or fails the search.
        """
        if not query.strip():
            return []
        body: dict[str, Any] = {
            **self._identity(conversation_id),
            "agent": "*",
            "query": query,
            "top_k": k,
            "namespace_scope": "this",
            "auto_touch": False,
        }
        if self.search_mode:
            body["search_mode"] = self.search_mode
        try:
            response = self._post("memory.search", body)
        except httpx.HTTPError:
            # log the payload — the benchmark log outlives the container
            logger.bind(scope="loom").error(
                "search failed: namespace={!r} query={!r}", body["namespace"], query
            )
            raise
        hits = []
        for hit in (response.get("results") or [])[:k]:
            session_id = str(hit.get("session_id") or "")
            hits.append(
                MemoryHit(
                    content=_content(hit),
                    score=hit.get("rank_score"),
                    # session-level only: a hit is an extracted fact, not a turn;
                    # summary and derived rows carry no session and say so
                    session_ids=[session_id] if session_id else [],
                    metadata={
                        "memory_key": hit.get("memory_key"),
                        "similarity": hit.get("similarity"),
                    },
                )
            )
        return hits

    def teardown(self) -> None:
        """Erase this conversation's namespace, and only this conversation's.

        The conversations running beside this one under `--workers N`
        share the server; anything wider would take them with it.
        """
        if self._conversation_id is not None and getattr(self, "client", None):
            namespace = _namespace(self._conversation_id)
            try:
                self._post(
                    "erasure.request",
                    {
                        "org": self.org,
                        "scope_type": "namespace_list",
                        "scope_value": json.dumps({"namespaces": [namespace]}),
                        "requester": REQUESTER,
                        # no external trace backends hold benchmark rows
                        "external": False,
                    },
                )
            except httpx.HTTPError:
                # teardown must not fail a scored run
                logger.bind(scope="loom").warning(
                    "could not erase namespace {!r}", namespace
                )
        if getattr(self, "client", None):
            self.client.close()

    def stats(self) -> dict:
        """Report what this run stored, and how it searched."""
        return {
            "sessions": self._sessions,
            "memories_written": self._written,
            "search_mode": self.search_mode or "server default",
        }
