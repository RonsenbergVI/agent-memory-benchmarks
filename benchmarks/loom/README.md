# loom

Integration for [ClickHouse/loom](https://github.com/ClickHouse/loom), over Loom's HTTP API (`POST /v1/<op>`, see [the memory operations reference](https://github.com/ClickHouse/loom/blob/main/docs/reference/operations/memory.md)). No client SDK is involved: each op is one JSON request and one JSON answer, so the adapter uses `httpx` directly.

## The server is Loom Lite, built from PyPI

`server.Dockerfile` pip-installs `clickhouse-loom-lite` at a pinned version (1.5.0) on `python:3.13-slim`. Lite is the released Loom server with its ClickHouse engine embedded (chDB), so the stack is one server container and no separate database. It keeps its data in the `loom-data` volume; `down -v` wipes it.

Lite only listens on `127.0.0.1`, so the `benchmark` service shares the server's network namespace (`network_mode: service:loom`) and talks to `http://127.0.0.1:7777`. The server runs with auth off (`LOOM_IDENTITY_PROVIDER=single-user`): no port is published and the benchmark is the only caller.

`system_version` is the server's release, read from `GET /mcp/server-card`, so a bump lands as a new row.

## Models are the server's

Extraction and embedding run inside the server, configured by compose from `LOOM_LLM_PROVIDER`, `LOOM_LLM_MODEL` and `LOOM_EMBEDDING_MODEL` (defaults: `openai`, `gpt-5-mini`, `text-embedding-3-small`). The benchmark service gets the same values and the adapter refuses an `--llm` / `--embedding` the server is not running, the same way hindsight does. An anthropic LLM reads `ANTHROPIC_API_KEY`; embeddings stay on OpenAI.

## Cost is partly measured

`memory.set_from_messages` returns what its extraction cost (`tokens_in`, `tokens_out`, and `segments`, the number of extraction calls), and the adapter books those. Embedding calls, on ingest and on search, are not reported back, so `usage_coverage = "partial"`.

## Parameters

| `--param` | Default | What it changes |
| --- | --- | --- |
| `search_mode` | server default (`rrf`) | `memory.search` fusion mode: `semantic`, `lexical`, `hybrid`, `bm25_hybrid`, `related`, `graph`, `rrf`, `temporal`. |
| `base_url` | `LOOM_BASE_URL`, else `http://localhost:7777` | Which server to measure. |
| `timeout` | `300` | Client timeout in seconds. |

Environment only: `LOOM_API_KEY` (bearer token, for a server that requires one) and `LOOM_ORG` (default `dev`).

## Notes

- **Isolation is a namespace** (`amb-<conversation id>`), named on every write and every search with `namespace_scope="this"`, so a search cannot reach another conversation. Teardown erases exactly that namespace with `erasure.request`.
- **Ingest is one `memory.set_from_messages` per session**, in order. Both speakers are people, so every turn is a `user` message with the speaker as `name` and at the front of the text. The session date goes in `observation_date`, so "yesterday" in a turn resolves to a real date. A session over 400 turns (the op's limit) is sent in several calls under the same `session_id`.
- **Provenance is session-level.** A hit is an extracted fact and carries the `session_id` it was written under. Summary and derived rows have none and come back without `session_ids`.
- **Search is `memory.search`** with `top_k = k` and `auto_touch: false`, so evaluation reads do not feed Loom's recall-usage signal back into ranking. The agent gets one tool, `memory_search`. Each hit's text starts with its dates, the way Loom's own LoCoMo harness shows them to a reader: the date the fact is about, then the date it was said when the two differ.
- `memory.ask` is not used: it writes Loom's own answer, and here the answer is the question agent's job.

## Running it

```bash
docker compose -p loom-smoke -f benchmarks/loom/docker-compose.yaml \
  run --build --rm benchmark run --system loom \
  --dataset locomo --model anthropic:claude-haiku-5-5 --limit 1 --turns 40 --questions 5
docker compose -p loom-smoke -f benchmarks/loom/docker-compose.yaml down -v
```

Against a Loom you already run, skip compose:

```bash
uv sync --package loom-benchmark
LOOM_BASE_URL=http://localhost:7777 LOOM_LLM_MODEL=gpt-5-mini \
  LOOM_EMBEDDING_MODEL=text-embedding-3-small \
  uv run amb run --system loom --dataset locomo --model anthropic:claude-haiku-5-5 \
  --limit 1 --turns 40 --questions 5
```

The adapter's unit tests mock the HTTP API and need no server:

```bash
uv run --package loom-benchmark --group dev pytest benchmarks/loom/tests
```
