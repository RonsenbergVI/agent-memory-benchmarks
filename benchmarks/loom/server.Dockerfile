# The Loom server itself — the system under test. Loom Lite: the released
# server with its ClickHouse engine embedded (chDB), one process and no
# database service, from the published `clickhouse-loom-lite` distribution.
FROM python:3.13-slim

ARG LOOM_VERSION=1.5.0

RUN pip install --no-cache-dir "clickhouse-loom-lite==${LOOM_VERSION}"

# Lite serves on 127.0.0.1 only; the benchmark service shares this
# container's network namespace (compose `network_mode`) to reach it.
ENTRYPOINT ["clickhouse-loom-lite", "--path", "/data", "--port", "7777"]
