"""Model access: any OpenAI-compatible endpoint, with recordings.

The same client talks to llama.cpp on a laptop and to the Cortex REST API of a Snowflake account:

    SNOWGAUGE_MODELS="qwen3.5-4b=http://127.0.0.1:8080/v1"
    SNOWGAUGE_MODELS="claude-sonnet-4-5=https://<account>.snowflakecomputing.com/api/v2/cortex/v1"

The second one also needs an access token in SNOWGAUGE_API_KEY.

Recordings make evals repeatable: in replay mode every answer comes from a file and no model is needed.
"""

import base64
import gzip
import hashlib
import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ..retrieval.search import Vectors

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    tool: str | None
    arguments: str  # JSON as written by the model, or plain text when no tool was called
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def endpoints(variable: str) -> dict[str, str]:
    pairs = [item.split("=", 1) for item in os.environ.get(variable, "").split(",") if "=" in item]
    return {name.strip(): url.strip().rstrip("/") for name, url in pairs}


def _post(url: str, payload: dict[str, Any], timeout: float = 1800, attempts: int = 7) -> dict[str, Any]:
    key = os.environ.get("SNOWGAUGE_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for attempt in range(1, attempts + 1):
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
        except httpx.TransportError as error:
            if attempt == attempts:
                raise ModelError(f"cannot reach the model: {type(error).__name__}") from error
        else:
            if response.is_success:
                return response.json()
            if response.status_code not in RETRY_STATUS or attempt == attempts:
                raise ModelError(f"the model answered {response.status_code}: {response.text[:300]}")
        time.sleep(0.5 * 2**attempt)
    raise AssertionError("unreachable")


class Recording:
    """Answers by request. The file is sorted, so that recording again gives a readable diff."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, Any] = {}
        self._lock = threading.Lock()
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as lines:
                self.entries = dict(json.loads(line) for line in lines)

    @staticmethod
    def key(request: Any) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lines = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sorted(self.entries.copy().items()))
            self.path.write_bytes(gzip.compress(lines.encode(), mtime=0))


class ChatModel:
    def __init__(self, model: str, recording: Recording | None = None, live: bool = True) -> None:
        self.model = model
        self.recording = recording
        self.url = endpoints("SNOWGAUGE_MODELS").get(model) if live else None
        if live and not self.url:
            raise ModelError(f"SNOWGAUGE_MODELS has no endpoint for '{model}'")

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 500,
        force: str | None = None,
    ) -> Completion:
        """Lets the model call a tool. `force` names the only one it may call."""
        request = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": force}} if force else "required",
            "parallel_tool_calls": False,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        key = Recording.key(request)
        if self.recording and key in self.recording.entries:
            return Completion(**self.recording.entries[key])
        if not self.url:
            raise ModelError(f"no recorded answer from {self.model} for this request; record it with a live model")
        started = time.perf_counter()
        extra = {} if "snowflakecomputing.com" in self.url else {"chat_template_kwargs": {"enable_thinking": False}}
        body = _post(f"{self.url}/chat/completions", {**request, **extra})
        message, usage = body["choices"][0]["message"], body.get("usage") or {}
        calls = message.get("tool_calls") or []
        completion = Completion(
            tool=calls[0]["function"]["name"] if calls else None,
            arguments=calls[0]["function"]["arguments"] if calls else message.get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=round(time.perf_counter() - started, 2),
        )
        if self.recording is not None:
            self.recording.entries[key] = asdict(completion)
        return completion


class EmbeddingModel:
    """Unit-length text embeddings. Vectors are recorded as 16-bit floats, which does not change any ranking here."""

    def __init__(self, model: str = "bge-small-en-v1.5", recording: Recording | None = None, live: bool = True) -> None:
        self.model = model
        self.recording = recording if recording is not None else Recording(Path(os.devnull + ".none"))
        self.url = endpoints("SNOWGAUGE_EMBEDDINGS").get(model) if live else None

    def __call__(self, texts: Sequence[str]) -> Vectors:
        keys = [Recording.key([self.model, text]) for text in texts]
        missing = [i for i, key in enumerate(keys) if key not in self.recording.entries]
        if missing and not self.url:
            raise ModelError("no recorded embedding for this text, and SNOWGAUGE_EMBEDDINGS is not set")
        for at in range(0, len(missing), 16):
            batch = missing[at : at + 16]
            body = _post(f"{self.url}/embeddings", {"model": self.model, "input": [texts[i] for i in batch]})
            for i, item in zip(batch, sorted(body["data"], key=lambda d: d["index"]), strict=True):
                vector = np.asarray(item["embedding"], dtype=np.float32)
                half = (vector / np.linalg.norm(vector)).astype(np.float16)
                self.recording.entries[keys[i]] = base64.b64encode(half.tobytes()).decode()
        vectors = [np.frombuffer(base64.b64decode(self.recording.entries[key]), dtype=np.float16) for key in keys]
        return np.stack(vectors).astype(np.float32)
