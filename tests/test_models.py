"""The model client: recordings, retries, and the request that the Cortex REST API expects."""

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from snowgauge.agent import models
from snowgauge.agent.models import ChatModel, EmbeddingModel, ModelError, Recording

MESSAGES = [{"role": "user", "content": "How many orders?"}]
TOOLS = [{"type": "function", "function": {"name": "query_metric", "parameters": {"type": "object"}}}]


class Server:
    """Answers like an OpenAI-compatible endpoint and remembers the requests."""

    def __init__(self, *statuses: int) -> None:
        self.statuses = list(statuses)
        self.requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def post(self, url: str, json: dict[str, Any], headers: dict[str, str], timeout: float) -> httpx.Response:
        self.requests.append((url, json, headers))
        status = self.statuses.pop(0) if self.statuses else 200
        if url.endswith("/embeddings"):
            body: dict[str, Any] = {
                "data": [{"index": i, "embedding": [3.0, 4.0]} for i, _ in enumerate(json["input"])]
            }
        else:
            call = {"function": {"name": "query_metric", "arguments": '{"metric": "orders"}'}}
            usage = {"prompt_tokens": 12, "completion_tokens": 5}
            body = {"choices": [{"message": {"tool_calls": [call]}}], "usage": usage}
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    fake = Server()
    monkeypatch.setattr(httpx, "post", fake.post)
    monkeypatch.setattr(models.time, "sleep", lambda _: None)
    monkeypatch.setenv("SNOWGAUGE_MODELS", "local=http://127.0.0.1:8080/v1")
    monkeypatch.setenv("SNOWGAUGE_EMBEDDINGS", "bge-small-en-v1.5=http://127.0.0.1:8081/v1")
    monkeypatch.delenv("SNOWGAUGE_API_KEY", raising=False)
    return fake


def test_a_recorded_answer_needs_no_model(server: Server, tmp_path: Path) -> None:
    recording = Recording(tmp_path / "answers.jsonl.gz")
    first = ChatModel("local", recording).complete(MESSAGES, TOOLS)
    assert (first.tool, json.loads(first.arguments), first.prompt_tokens) == ("query_metric", {"metric": "orders"}, 12)
    recording.save()
    replayed = ChatModel("local", Recording(tmp_path / "answers.jsonl.gz"), live=False)
    assert replayed.complete(MESSAGES, TOOLS) == first
    assert len(server.requests) == 1
    with pytest.raises(ModelError, match="no recorded answer"):
        replayed.complete([{"role": "user", "content": "How many returns?"}], TOOLS)


def test_recordings_are_reproducible(tmp_path: Path) -> None:
    files = []
    for name, order in (("a", ["x", "y"]), ("b", ["y", "x"])):
        recording = Recording(tmp_path / name)
        recording.entries = {key: key * 2 for key in order}
        recording.save()
        files.append((tmp_path / name).read_bytes())
    assert files[0] == files[1]


def test_cortex_gets_what_its_documentation_asks_for(server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    """https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api"""
    monkeypatch.setenv("SNOWGAUGE_MODELS", "claude-sonnet-4-5=https://org-acct.snowflakecomputing.com/api/v2/cortex/v1")
    monkeypatch.setenv("SNOWGAUGE_API_KEY", "a-token")
    ChatModel("claude-sonnet-4-5").complete(MESSAGES, TOOLS)
    url, body, headers = server.requests[0]
    assert url == "https://org-acct.snowflakecomputing.com/api/v2/cortex/v1/chat/completions"
    assert headers == {"Authorization": "Bearer a-token"}
    assert body["model"] == "claude-sonnet-4-5"
    assert "chat_template_kwargs" not in body  # a llama.cpp extension that Cortex does not know


def test_busy_models_are_asked_again(server: Server) -> None:
    server.statuses = [503, 429, 200]
    assert ChatModel("local").complete(MESSAGES, TOOLS).tool == "query_metric"
    server.statuses = [400]
    with pytest.raises(ModelError, match="answered 400"):
        ChatModel("local").complete(MESSAGES, TOOLS)
    assert len(server.requests) == 4  # a bad request is not repeated


def test_a_model_without_an_endpoint_is_an_error(server: Server) -> None:
    with pytest.raises(ModelError, match="no endpoint for 'other'"):
        ChatModel("other")


def test_embeddings_are_normalized_and_recorded(server: Server, tmp_path: Path) -> None:
    recording = Recording(tmp_path / "vectors.jsonl.gz")
    embed = EmbeddingModel(recording=recording)
    vectors = embed(["a", "b", "a"])
    assert vectors.shape == (3, 2)
    assert np.allclose(vectors[0], [0.6, 0.8], atol=1e-3)
    embed(["b"])
    assert len(server.requests) == 1
