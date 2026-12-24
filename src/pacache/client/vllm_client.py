import json
import time

import httpx

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"


class VLLMClient:
    def __init__(self, base_url: str = "http://localhost:8000", model: str = MODEL, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # vLLM's HTTP server closes idle keep-alive connections after 5 s; close ours first, or a request at a low
        # arrival rate can land on a connection the server already closed (httpx.ReadError).
        self.http = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=100,
                                                                            keepalive_expiry=1.0))

    async def close(self):
        await self.http.aclose()

    async def complete(self, prompt, max_tokens: int = 1, cache_salt: str | None = None,
                       extra: dict | None = None, headers: dict | None = None) -> dict:
        """Stream one completion; prompt is a token id list or a raw string."""
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}}
        if cache_salt is not None:
            body["cache_salt"] = cache_salt
        if extra:
            body.update(extra)
        text, usage, metrics, t_first = [], None, None, None
        t0 = time.perf_counter()
        async with self.http.stream("POST", f"{self.base_url}/v1/completions", json=body, headers=headers) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            buf = ""
            # Split on "\n" only: aiter_lines also splits on "\x85" and " ", which a generated token can contain.
            async for chunk in r.aiter_text():
                buf += chunk
                *lines, buf = buf.split("\n")
                for line in lines:
                    line = line.rstrip("\r")
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    if t_first is None:
                        t_first = time.perf_counter()
                    d = json.loads(line[6:])
                    for c in d.get("choices") or []:
                        text.append(c.get("text") or "")
                    if d.get("usage"):
                        usage = d["usage"]
                        metrics = d.get("metrics") or metrics
        t_end = time.perf_counter()
        usage = usage or {}
        details = usage.get("prompt_tokens_details") or {}
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens", 0) or 0,
            "completion_tokens": usage.get("completion_tokens"),
            "ttft_client_ms": (t_first - t0) * 1e3 if t_first else None,
            "ttft_server_ms": (metrics or {}).get("time_to_first_token_ms"),
            "e2e_ms": (t_end - t0) * 1e3,
            "text": "".join(text),
        }

    async def reset_prefix_cache(self, retries: int = 20) -> None:
        for _ in range(retries):
            r = await self.http.post(f"{self.base_url}/reset_prefix_cache")
            if r.status_code == 200 and r.json().get("success") is True:
                return
            time.sleep(0.2)
        raise RuntimeError("reset_prefix_cache did not return success=true")

    async def metrics_text(self) -> str:
        return (await self.http.get(f"{self.base_url}/metrics")).text
