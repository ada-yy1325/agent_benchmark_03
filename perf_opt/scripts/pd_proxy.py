#!/usr/bin/env python3
"""
PD Proxy for vLLM-Ascend Mooncake PD disaggregation (multi-P multi-D).

Supports 1P+1D, 2P+2D, 2P+1D etc.

Usage:
  # Legacy 1P+1D
  python3 pd_proxy.py --prefill-url http://127.0.0.1:8000 --decode-url http://127.0.0.1:8001 --port 8002

  # Multi-P multi-D
  python3 pd_proxy.py \\
    --prefill-urls http://127.0.0.1:8000,http://127.0.0.1:8001 \\
    --decode-urls http://127.0.0.1:8100,http://127.0.0.1:8101 \\
    --port 8002

Routing (per request):
  1. Pick P node via round-robin
  2. P prefill (do_remote_decode, max_tokens=1)
  3. Query P's bootstrap :8998 for engine_id
  4. Pick D node via round-robin (independent from P pick)
  5. D decode with kv_transfer_params
"""

import argparse
import asyncio
import json
import logging
import time
import uuid
from typing import List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="PD proxy (multi-P multi-D)")
parser.add_argument("--prefill-url", default=None,
                    help="Single P URL (legacy 1P mode)")
parser.add_argument("--decode-url", default=None,
                    help="Single D URL (legacy 1D mode)")
parser.add_argument("--prefill-urls", default=None,
                    help="Comma-separated P URLs, e.g. http://127.0.0.1:8000,http://127.0.0.1:8001")
parser.add_argument("--decode-urls", default=None,
                    help="Comma-separated D URLs")
parser.add_argument("--port", type=int, default=8002)
parser.add_argument("--host", default="0.0.0.0")
parser.add_argument("--timeout", type=float, default=600)
parser.add_argument("--serial", action="store_true",
                    help="Use V2 serial mode (P first, then D) instead of parallel V3")
args_parsed = parser.parse_args()

# Build URL lists (support both legacy single-URL and new multi-URL)
if args_parsed.prefill_urls:
    P_URLS = [u.strip() for u in args_parsed.prefill_urls.split(",")]
elif args_parsed.prefill_url:
    P_URLS = [args_parsed.prefill_url]
else:
    P_URLS = ["http://127.0.0.1:8000"]

if args_parsed.decode_urls:
    D_URLS = [u.strip() for u in args_parsed.decode_urls.split(",")]
elif args_parsed.decode_url:
    D_URLS = [args_parsed.decode_url]
else:
    D_URLS = ["http://127.0.0.1:8001"]

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [proxy] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pd_proxy")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title=f"PD-Proxy-{len(P_URLS)}P{len(D_URLS)}D")

# Shared httpx client (connection pooling)
client: Optional[httpx.AsyncClient] = None

# Round-robin counters
_p_idx = 0
_d_idx = 0
_lock = asyncio.Lock()

# Mode
serial_mode: bool = args_parsed.serial

# Cached engine_id per P host (fetched once at startup or first use)
_engine_id_cache: dict[str, str] = {}


async def _next_p() -> str:
    global _p_idx
    async with _lock:
        url = P_URLS[_p_idx % len(P_URLS)]
        _p_idx += 1
        return url


async def _next_d() -> str:
    global _d_idx
    async with _lock:
        url = D_URLS[_d_idx % len(D_URLS)]
        _d_idx += 1
        return url


async def _ensure_engine_id(prefill_host: str) -> Optional[str]:
    """Get cached engine_id or query bootstrap once."""
    if prefill_host in _engine_id_cache:
        return _engine_id_cache[prefill_host]
    try:
        resp = await client.get(
            f"http://{prefill_host}:8998/query",
            timeout=httpx.Timeout(5.0),
        )
        resp.raise_for_status()
        data = resp.json()
        if "0" in data and "engine_id" in data["0"]:
            engine_id = data["0"]["engine_id"]
            _engine_id_cache[prefill_host] = engine_id
            logger.info(f"cached engine_id for {prefill_host}={engine_id[:40]}...")
            return engine_id
    except Exception as e:
        logger.warning(f"Failed to cache engine_id for {prefill_host}: {e}")
    return None


@app.on_event("startup")
async def startup():
    global client
    client = httpx.AsyncClient(timeout=httpx.Timeout(args_parsed.timeout))
    logger.info(f"Proxy started: {len(P_URLS)}P x {len(D_URLS)}D")
    for u in P_URLS:
        logger.info(f"  P: {u}")
    for u in D_URLS:
        logger.info(f"  D: {u}")


@app.on_event("shutdown")
async def shutdown():
    global client
    if client:
        await client.aclose()
        client = None


# ---------------------------------------------------------------------------
# Two-stage routing
# ---------------------------------------------------------------------------

def _extract_host(url: str) -> str:
    """Extract host from http://host:port."""
    return url.split("://")[1].split(":")[0]


def _build_prefill_payload(original: dict, transfer_id: str) -> dict:
    """Build payload for prefill-only request to P."""
    payload = original.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": transfer_id,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    return payload


async def pd_route(api_path: str, req_data: dict, request: Request) -> StreamingResponse:
    """Multi-P multi-D routing: P prefill and D decode in parallel.
    
    V3: P and D requests are sent concurrently. D defers until
    Mooncake KV is ready (pushed by P asynchronously).
    This overlaps P's prefill time with D's KV fetch + setup.
    
    V2 serial mode (--serial): sends P first, waits for completion,
    then sends D. This avoids D-side defer/scheduler overhead
    because KV is already available when D receives the request."""
    transfer_id = f"pd-{uuid.uuid4().hex[:12]}"
    stream_flag = bool(req_data.get("stream", False))
    prompt_len = len(req_data.get("prompt", ""))
    output_len = req_data.get("max_tokens", req_data.get("max_completion_tokens", 0))

    # ── Pick P & D nodes ──
    prefill_url = await _next_p()
    prefill_host = _extract_host(prefill_url)
    decode_url = await _next_d()

    t0 = time.perf_counter()

    if serial_mode:
        # ── V2 serial mode: P first, then D ──
        prefill_payload = _build_prefill_payload(req_data, transfer_id)
        t_s1_start = time.perf_counter()
        try:
            p_resp = await client.post(
                f"{prefill_url}{api_path}", json=prefill_payload,
                timeout=httpx.Timeout(args_parsed.timeout),
            )
            p_resp.raise_for_status()
        except Exception as e:
            logger.error(f"[{transfer_id}] Stage1 P={prefill_url} failed: {e}")
            raise
        t_s1_done = time.perf_counter()

        # Get engine_id
        engine_id = await _ensure_engine_id(prefill_host)

        # Build D payload
        req_data["kv_transfer_params"] = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "transfer_id": transfer_id,
            "remote_engine_id": engine_id,
            "remote_bootstrap_addr": f"http://{prefill_host}:8998",
        }

        # Send to D
        decode_req = client.build_request(
            "POST", f"{decode_url}{api_path}", json=req_data,
            timeout=httpx.Timeout(args_parsed.timeout),
        )
        t_decode_send = time.perf_counter()
        decode_resp = await client.send(decode_req, stream=True)
        decode_resp.raise_for_status()

        t_first_token = time.perf_counter()

        async def stream_response():
            byte_count = 0
            first_token_seen = False
            t_first = t_first_token
            try:
                async for chunk in decode_resp.aiter_bytes():
                    byte_count += len(chunk)
                    if not first_token_seen and byte_count > 0:
                        first_token_seen = True
                        t_first = time.perf_counter()
                    yield chunk
            finally:
                await decode_resp.aclose()
                t_total = time.perf_counter() - t0
                t_s1 = t_s1_done - t_s1_start
                t_s3 = t_first - t_decode_send
                logger.info(
                    f"[PERF_V2S {transfer_id[:8]}] prompt={prompt_len} out={output_len} "
                    f"S1_prefill={t_s1:.3f}s S3_Dsetup={t_s3:.3f}s total={t_total:.3f}s"
                )

        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream" if stream_flag else "application/json",
            headers={"X-Request-ID": transfer_id, "X-PD-Proxy": "v2-serial"},
        )

    # ── V3 parallel mode ──

    # ── Build P payload ──
    prefill_payload = _build_prefill_payload(req_data, transfer_id)

    # ── Build D payload ──
    req_data["kv_transfer_params"] = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "transfer_id": transfer_id,
        "remote_engine_id": engine_id,
        "remote_bootstrap_addr": f"http://{prefill_host}:8998",
    }

    t0 = time.perf_counter()

    # ── Send P and D concurrently ──
    # P: prefill + KV send (fire-and-forget, but we keep a task for error checking)
    p_task = asyncio.create_task(
        client.post(f"{prefill_url}{api_path}", json=prefill_payload,
                    timeout=httpx.Timeout(args_parsed.timeout)),
    )

    # D: decode (streaming), starts immediately, defers until KV ready
    decode_req = client.build_request(
        "POST", f"{decode_url}{api_path}", json=req_data,
        timeout=httpx.Timeout(args_parsed.timeout),
    )
    t_decode_send = time.perf_counter()
    decode_resp = await client.send(decode_req, stream=True)

    # Check P task for errors (non-blocking, but will raise if P failed)
    async def _check_p():
        try:
            p_resp = await p_task
            p_resp.raise_for_status()
        except Exception as e:
            logger.error(f"[{transfer_id}] P={prefill_url} failed: {e}")

    asyncio.create_task(_check_p())

    # ── Stream from D ──
    decode_resp.raise_for_status()
    t_first_token = time.perf_counter()
    ct = decode_resp.headers.get("content-type",
        "text/event-stream" if stream_flag else "application/json")

    async def stream_response():
        byte_count = 0
        first_token_seen = False
        t_first = t_first_token
        try:
            async for chunk in decode_resp.aiter_bytes():
                byte_count += len(chunk)
                if not first_token_seen and byte_count > 0:
                    first_token_seen = True
                    t_first = time.perf_counter()
                yield chunk
        finally:
            await decode_resp.aclose()
            t_total = time.perf_counter() - t0
            t_s3 = t_first - t_decode_send
            logger.info(
                f"[PERF_V3 {transfer_id[:8]}] prompt={prompt_len} out={output_len} "
                f"D_first_token={t_s3:.3f}s total={t_total:.3f}s"
            )

    return StreamingResponse(
        stream_response(),
        media_type=ct,
        headers={"X-Request-ID": transfer_id, "X-PD-Proxy": "v3-parallel"},
    )


@app.post("/v1/completions")
async def completions(request: Request):
    req_data = await request.json()
    return await pd_route("/v1/completions", req_data, request)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    req_data = await request.json()
    return await pd_route("/v1/chat/completions", req_data, request)


@app.get("/health")
async def health():
    return {"status": "ok", "prefill": P_URLS, "decode": D_URLS}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host=args_parsed.host, port=args_parsed.port, log_level="warning")