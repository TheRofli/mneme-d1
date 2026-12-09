"""Async HTTP client for OmniJev/Flide `/v1/systemone` with strict context-length guard.

Implements Stage E2 engineering invariants (ADR-028, E1 S2):
- Batched wire format `POST /v1/systemone` with `{"requests": [...]}` (chunks <= `max_batch_size`).
- Option-order debiasing via `?debias=<k>` query parameter when `debias > 1`.
- Mandatory client-side context length check against `MAX_CONTEXT_TOKENS = 16384`.
- Canonical probability normalization via `mneme_d1.experiments.serving.schema.normalize_answer`.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol, runtime_checkable

import httpx

from mneme_d1.experiments.serving.schema import normalize_answer

MAX_CONTEXT_TOKENS: int = 16384


class TokenLimitExceededError(ValueError):
    """Raised when an input `(state, questions)` exceeds the context token limit."""

    def __init__(
        self,
        token_count: int,
        limit: int = MAX_CONTEXT_TOKENS,
        *,
        estimated: bool = False,
    ) -> None:
        self.token_count = int(token_count)
        self.limit = int(limit)
        self.estimated = bool(estimated)
        kind = "estimated" if self.estimated else "actual"
        super().__init__(
            f"Context length {self.token_count} ({kind} tokens) exceeds limit {self.limit}."
        )


def _serialize_input_for_counting(state: Any, questions: dict[str, Any]) -> str:
    """Serialize `(state, questions)` deterministically without altering key order."""
    if isinstance(state, str):
        state_text = state
    else:
        state_text = json.dumps(state, ensure_ascii=False, sort_keys=False)
    questions_text = json.dumps(questions, ensure_ascii=False, sort_keys=False)
    return f"{state_text}\n{questions_text}"


def estimate_tokens(text: str) -> int:
    """Conservative deterministic UTF-8 token count estimator when no tokenizer is loaded."""
    return max(len(text) // 2, len(text.encode("utf-8")) // 3) + 128


def count_tokens(
    state: Any,
    questions: dict[str, Any],
    token_counter: Any | None = None,
) -> tuple[int, bool]:
    """Return `(token_count, is_estimated)` for `(state, questions)`.

    Supports:
    - `None` -> conservative deterministic UTF-8 estimator (`is_estimated=True`)
    - HuggingFace `tokenizers.Tokenizer` (`.encode(text).ids`)
    - HuggingFace `transformers` tokenizer (`.encode(text)` returning `list[int]`, or callable returning `{"input_ids": ...}`)
    - Plain callable `(text: str) -> int`
    """
    combined = _serialize_input_for_counting(state, questions)
    if token_counter is None:
        return estimate_tokens(combined), True

    if hasattr(token_counter, "encode") and callable(token_counter.encode):
        try:
            enc = token_counter.encode(combined, add_special_tokens=True)
        except TypeError:
            enc = token_counter.encode(combined)
        if hasattr(enc, "ids"):
            return len(enc.ids), False
        return len(enc), False

    if callable(token_counter):
        res = token_counter(combined)
        if isinstance(res, int):
            return res, False
        if isinstance(res, dict) and "input_ids" in res:
            return len(res["input_ids"]), False
        if hasattr(res, "ids"):
            return len(res.ids), False
        return int(res), False

    raise TypeError(f"Unsupported token_counter type: {type(token_counter).__name__}")


def check_token_limit(
    state: Any,
    questions: dict[str, Any],
    *,
    token_counter: Any | None = None,
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> int:
    """Verify `(state, questions)` fits within `max_tokens`; raise `TokenLimitExceededError` if not."""
    n_tokens, is_estimated = count_tokens(state, questions, token_counter=token_counter)
    if n_tokens > max_tokens:
        raise TokenLimitExceededError(n_tokens, limit=max_tokens, estimated=is_estimated)
    return n_tokens


@runtime_checkable
class SystemOneBackend(Protocol):
    """Minimal async protocol consumed by `AttributionEngine` (Flide or in-memory mock)."""

    async def evaluate_batch(
        self,
        items: list[tuple[Any, dict[str, Any]]],
        debias: int = 1,
        max_batch_size: int = 16,
    ) -> list[dict[str, dict[str, Any]]]:
        """Evaluate a batch of `(state, questions)` pairs and return canonical answers per item."""
        ...


def _extract_server_ms(resp_json: dict[str, Any], headers: httpx.Headers) -> float | None:
    for key in ("latency_ms", "forward_ms", "elapsed_ms"):
        if key in resp_json and resp_json[key] is not None:
            return float(resp_json[key])
    for hdr in ("x-flide-server-time-ms", "x-forward-time-ms", "x-latency-ms", "x-process-time-ms"):
        if hdr in headers:
            try:
                return float(headers[hdr])
            except ValueError:
                pass
    return None


class FlideClient:
    """Async HTTP client for OmniJev/Flide `POST /v1/systemone`."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 120.0,
        max_connections: int = 32,
        token_counter: Any | None = None,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        model_name: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1/systemone"):
            self.endpoint_url = cleaned
            self.base_url = cleaned[: -len("/v1/systemone")]
        else:
            self.base_url = cleaned
            self.endpoint_url = f"{cleaned}/v1/systemone"

        self.token_counter = token_counter
        self.max_context_tokens = int(max_context_tokens)
        self.model_name = model_name

        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
        else:
            limits = httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections,
            )
            self._client = httpx.AsyncClient(
                timeout=timeout_s,
                limits=limits,
                transport=transport,
            )

        self.total_forward_passes: int = 0
        self.total_http_calls: int = 0
        self.total_client_wall_ms: float = 0.0
        self.last_call_wall_ms: float = 0.0
        self.call_latencies_ms: list[float] = []
        self.call_records: list[dict[str, Any]] = []

    async def __aenter__(self) -> FlideClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def reset_stats(self) -> None:
        self.total_forward_passes = 0
        self.total_http_calls = 0
        self.total_client_wall_ms = 0.0
        self.last_call_wall_ms = 0.0
        self.call_latencies_ms.clear()
        self.call_records.clear()

    def check_token_limit(self, state: Any, questions: dict[str, Any]) -> int:
        """Check `(state, questions)` against `self.max_context_tokens`."""
        return check_token_limit(
            state,
            questions,
            token_counter=self.token_counter,
            max_tokens=self.max_context_tokens,
        )

    def _build_payload(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"state": state, "questions": questions}
        if self.model_name:
            payload["model"] = self.model_name
        return payload

    @staticmethod
    def _normalize_response_answers(
        questions: dict[str, Any],
        data: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected response item type from Flide: {type(data).__name__}")
        raw_answers = data.get("answers")
        if not isinstance(raw_answers, dict):
            raise RuntimeError(f"Missing 'answers' object in Flide response: {data!r}")
        diags = data.get("diagnostics") if isinstance(data.get("diagnostics"), dict) else {}
        norm: dict[str, dict[str, Any]] = {}
        for qid, qspec in questions.items():
            if qid not in raw_answers:
                raise RuntimeError(
                    f"Flide response missing answer for question {qid!r}; got keys {list(raw_answers.keys())}"
                )
            norm[qid] = normalize_answer(qspec, raw_answers[qid], diagnostics=diags.get(qid))
        return norm

    def _record_call(
        self,
        *,
        kind: str,
        n_items: int,
        debias: int,
        wall_ms: float,
        server_forward_ms: float | None,
    ) -> None:
        self.total_forward_passes += n_items
        self.total_http_calls += 1
        self.last_call_wall_ms = wall_ms
        self.total_client_wall_ms += wall_ms
        self.call_latencies_ms.append(wall_ms)
        self.call_records.append(
            {
                "kind": kind,
                "n_items": n_items,
                "debias": debias,
                "client_wall_ms": wall_ms,
                "server_forward_ms": server_forward_ms,
            }
        )

    async def evaluate_one(
        self,
        state: Any,
        questions: dict[str, Any],
        debias: int = 1,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate a single `(state, questions)` item via `POST /v1/systemone`."""
        if debias < 1:
            raise ValueError(f"debias must be >= 1, got {debias}")
        self.check_token_limit(state, questions)

        payload = self._build_payload(state, questions)
        params = {"debias": debias} if debias > 1 else None
        t0 = time.perf_counter()
        resp = await self._client.post(self.endpoint_url, json=payload, params=params)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise RuntimeError(
                f"Flide POST {self.endpoint_url} failed with HTTP {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        self._record_call(
            kind="one",
            n_items=1,
            debias=debias,
            wall_ms=wall_ms,
            server_forward_ms=_extract_server_ms(data, resp.headers) if isinstance(data, dict) else None,
        )
        return self._normalize_response_answers(questions, data)

    async def evaluate_batch(
        self,
        items: list[tuple[Any, dict[str, Any]]],
        debias: int = 1,
        max_batch_size: int = 16,
    ) -> list[dict[str, dict[str, Any]]]:
        """Evaluate a batch of `(state, questions)` items in chunks of `<= max_batch_size`.

        Uses Flide's batch wire format `{"requests": [...]}` -> `{"results": [...]}`
        and passes `?debias=<k>` on the POST URL when `debias > 1`.
        """
        if debias < 1:
            raise ValueError(f"debias must be >= 1, got {debias}")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if not items:
            return []

        # Fail fast on context overflow before sending any HTTP request.
        for state, questions in items:
            self.check_token_limit(state, questions)

        params = {"debias": debias} if debias > 1 else None
        results: list[dict[str, dict[str, Any]]] = []

        for start in range(0, len(items), max_batch_size):
            chunk = items[start : start + max_batch_size]
            payloads = [self._build_payload(st, qs) for st, qs in chunk]
            t0 = time.perf_counter()
            resp = await self._client.post(
                self.endpoint_url,
                json={"requests": payloads},
                params=params,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code != 200:
                raise RuntimeError(
                    f"Flide batch POST {self.endpoint_url} failed with HTTP {resp.status_code}: {resp.text[:500]}"
                )

            body = resp.json()
            if isinstance(body, list):
                resp_list = body
                server_ms = _extract_server_ms({}, resp.headers)
            elif isinstance(body, dict):
                resp_list = body.get("results", body.get("responses"))
                server_ms = _extract_server_ms(body, resp.headers)
            else:
                resp_list = None
                server_ms = None

            if not isinstance(resp_list, list) or len(resp_list) != len(chunk):
                raise RuntimeError(
                    f"Unexpected Flide batch response shape: expected list of length {len(chunk)}, got {type(body).__name__}"
                )

            self._record_call(
                kind="batch",
                n_items=len(chunk),
                debias=debias,
                wall_ms=wall_ms,
                server_forward_ms=server_ms,
            )

            for (_, qs), item_data in zip(chunk, resp_list):
                results.append(self._normalize_response_answers(qs, item_data))

        return results
