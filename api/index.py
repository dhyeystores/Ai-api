from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

try:
    from .gpt6_provider import chat_completion as gpt6_chat_completion
except ImportError:
    from gpt6_provider import chat_completion as gpt6_chat_completion

load_dotenv()

DEFAULT_KILO_URL = os.getenv(
    "KILO_API_URL", "https://api.kilo.ai/api/gateway/chat/completions"
)
DEFAULT_KILO_MODEL = os.getenv("KILO_DEFAULT_MODEL", "kilo-auto/free")
DEFAULT_VERCEL_GATEWAY_URL = os.getenv(
    "AI_GATEWAY_URL", "https://ai-gateway.vercel.sh/v1/chat/completions"
)
DEFAULT_VERCEL_GATEWAY_MODEL = os.getenv(
    "AI_GATEWAY_MODEL", "google/gemini-2.5-flash-lite"
)
MAX_FREE_COMPLETION_TOKENS = 32768
UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"
UI_DOCS_PATH = Path(__file__).resolve().parent.parent / "ui" / "docs.html"

app = FastAPI(
    title="AI API — Free Keyless Multi-Provider Gateway",
    version="1.2.0",
    description="Unified API gateway for 10 free keyless AI providers plus GPT-6.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass(frozen=True)
class ProviderConfig:
    id: str
    name: str
    chat_url: str
    models_url: str
    default_model: str
    api_key: str = ""
    models_kind: str = "openai"  # "openai", "list", "aihorde", "docs", "text", "static"


FREE_PROVIDERS: list[ProviderConfig] = [
    ProviderConfig(
        id="kilo",
        name="Kilo AI Gateway",
        chat_url=DEFAULT_KILO_URL,
        models_url="https://api.kilo.ai/api/gateway/models",
        default_model=DEFAULT_KILO_MODEL,
        api_key=os.getenv("KILO_API_KEY", "").strip(),
        models_kind="openai",
    ),
    ProviderConfig(
        id="grexlabs",
        name="GrexLabs",
        chat_url="https://api.grexlabs.in/v1/chat/completions",
        models_url="https://api.grexlabs.in/v1/models",
        default_model="auto:free",
        models_kind="openai",
    ),
    ProviderConfig(
        id="blockrun",
        name="BlockRun",
        chat_url="https://blockrun.ai/api/v1/chat/completions",
        models_url="https://blockrun.ai/api/v1/models",
        default_model="nvidia/nemotron-3-ultra-550b",
        models_kind="openai",
    ),
    ProviderConfig(
        id="vireonix",
        name="Vireonix",
        chat_url="https://vireonix.ai/v1/chat/completions",
        models_url="https://api.vireonix.ai/docs",
        default_model="auto",
        models_kind="docs",
    ),
    ProviderConfig(
        id="jarvisclaw",
        name="JarvisClaw",
        chat_url="https://api.jarvisclaw.ai/v1/chat/completions",
        models_url="https://api.jarvisclaw.ai/llms.txt",
        default_model="auto/free",
        models_kind="text",
    ),
    ProviderConfig(
        id="pollinations",
        name="Pollinations Classic",
        chat_url="https://text.pollinations.ai/openai",
        models_url="https://text.pollinations.ai/models",
        default_model="openai-fast",
        models_kind="list",
    ),
    ProviderConfig(
        id="ovh",
        name="OVHcloud AI Endpoints",
        chat_url="https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions",
        models_url="https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/models",
        default_model="gpt-oss-120b",
        models_kind="openai",
    ),
    ProviderConfig(
        id="llm7",
        name="LLM7.io",
        chat_url="https://api.llm7.io/v1/chat/completions",
        models_url="https://api.llm7.io/v1/models",
        default_model="gpt-oss:20b",
        models_kind="openai",
    ),
    ProviderConfig(
        id="apillmfree",
        name="API LLM Free",
        chat_url="https://api.apillmfree.com/v1/chat/completions",
        models_url="https://api.apillmfree.com/v1/models",
        default_model="free-ai",
        models_kind="openai",
    ),
    ProviderConfig(
        id="aihorde",
        name="AI Horde",
        chat_url="https://oai.aihorde.net/v1/chat/completions",
        models_url="https://aihorde.net/api/v2/status/models?type=text",
        default_model="<worker-model>",
        api_key="0000000000",
        models_kind="aihorde",
    ),
    ProviderConfig(
        id="gpt6",
        name="GPT-6",
        chat_url="internal://gpt6",
        models_url="",
        default_model="gpt-6",
        models_kind="static",
    ),
]

FREE_PROVIDERS_BY_ID: dict[str, ProviderConfig] = {p.id: p for p in FREE_PROVIDERS}


@dataclass
class AIResponse:
    content: str
    model: str
    provider: str | None = None
    reasoning: str | None = None
    usage: dict[str, Any] | None = None


class AIClientError(RuntimeError):
    """Raised when all upstream providers fail."""


class AIClient:
    """Unified async client for free keyless AI providers + GPT-6."""

    def __init__(
        self,
        api_url: str = DEFAULT_KILO_URL,
        timeout: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        self.api_url = api_url
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _extract_error(resp: httpx.Response) -> str:
        try:
            data = resp.json()
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            if err:
                return str(err)
            if data.get("detail"):
                return str(data["detail"])
        except Exception:
            pass
        return f"HTTP {resp.status_code}: {resp.text[:300]}"

    def _providers(
        self, requested_model: str, provider_id: str | None = None
    ) -> list[tuple[str, str, str, str]]:
        """Build ordered list of (provider_id, url, api_key, model) providers."""
        pid = (provider_id or "").strip().lower()
        if pid and pid != "auto":
            p = FREE_PROVIDERS_BY_ID.get(pid)
            if not p:
                raise ValueError(f"Unknown provider: {provider_id}")
            use_default = requested_model in ("", "auto") or (
                pid != "kilo" and requested_model == DEFAULT_KILO_MODEL
            )
            chosen = p.default_model if use_default else requested_model
            return [(p.id, p.chat_url, p.api_key, chosen)]

        out: list[tuple[str, str, str, str]] = []
        oai_base = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
        oai_key = os.getenv("OPENAI_API_KEY", "").strip()
        oai_model = os.getenv("OPENAI_MODEL", "").strip() or "gpt-6-luna"
        if oai_base and oai_key:
            url = oai_base if oai_base.endswith("/chat/completions") else f"{oai_base}/chat/completions"
            chosen = oai_model if requested_model in ("", "auto", DEFAULT_KILO_MODEL, "gpt-4o") else requested_model
            out.append(("openai", url, oai_key, chosen))

        gw_key = os.getenv("AI_GATEWAY_API_KEY", "").strip()
        if gw_key:
            out.append(("vercel-gateway", DEFAULT_VERCEL_GATEWAY_URL, gw_key, DEFAULT_VERCEL_GATEWAY_MODEL))

        is_generic = requested_model in ("", "auto", DEFAULT_KILO_MODEL, "gpt-4o")
        for p in FREE_PROVIDERS:
            chosen = p.default_model if is_generic else requested_model
            out.append((p.id, p.chat_url, p.api_key, chosen))
        return out

    @staticmethod
    async def _resolve_aihorde_model(client: httpx.AsyncClient) -> str | None:
        """Pick the highest-capacity active text model from AI Horde."""
        try:
            resp = await client.get(
                "https://aihorde.net/api/v2/status/models?type=text",
                timeout=8.0,
            )
            if resp.status_code == 200:
                items = resp.json()
                if isinstance(items, list) and items:
                    items.sort(key=lambda m: (m.get("count") or 0, m.get("performance") or 0), reverse=True)
                    name = items[0].get("name")
                    if name:
                        return str(name)
        except Exception:
            pass
        return None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = DEFAULT_KILO_MODEL,
        provider: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> AIResponse:
        clamped_tokens = max(1, min(int(max_tokens), MAX_FREE_COMPLETION_TOKENS))
        last_error: str = "Unknown error"
        providers = self._providers(model, provider)
        retries = self.max_retries if len(providers) == 1 else 0

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for pid, url, api_key, target_model in providers:
                if pid == "gpt6":
                    try:
                        res = await asyncio.to_thread(gpt6_chat_completion, messages, target_model)
                        return AIResponse(
                            content=res["content"],
                            model=res["model"],
                            provider="gpt6",
                        )
                    except Exception as exc:
                        last_error = f"gpt6: {exc}"
                        continue

                if pid == "aihorde" and target_model in ("", "auto", "<worker-model>"):
                    resolved = await self._resolve_aihorde_model(client)
                    if not resolved:
                        last_error = "aihorde: no active worker models available."
                        continue
                    target_model = resolved

                payload = {
                    "model": target_model,
                    "messages": messages,
                    "max_tokens": clamped_tokens,
                    "temperature": float(temperature),
                    "stream": False,
                }
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                for attempt in range(retries + 1):
                    try:
                        resp = await client.post(url, json=payload, headers=headers)
                    except httpx.HTTPError as exc:
                        last_error = f"{pid}: Network error: {exc}"
                        if attempt < retries:
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        break

                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices") or []
                        if not choices:
                            last_error = f"{pid}: Empty choices returned by API."
                            break
                        msg = choices[0].get("message") or {}
                        content = (msg.get("content") or "").strip()
                        reasoning = (msg.get("reasoning") or "").strip() or None
                        resolved_model = (
                            resp.headers.get("X-Kilo-Resolved-Model")
                            or data.get("model")
                            or target_model
                        )
                        return AIResponse(
                            content=content,
                            model=resolved_model,
                            provider=pid,
                            reasoning=reasoning,
                            usage=data.get("usage"),
                        )

                    if resp.status_code == 429 and attempt < retries:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue

                    last_error = f"{pid}: {self._extract_error(resp)}"
                    break

        raise AIClientError(last_error)


ai_client = AIClient()


class ChatRequest(BaseModel):
    prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    system_prompt: str | None = "You are a helpful, concise AI assistant."
    model: str = DEFAULT_KILO_MODEL
    provider: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.7


class OpenAIChatRequest(BaseModel):
    model: str = DEFAULT_KILO_MODEL
    messages: list[dict[str, Any]]
    provider: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.7
    stream: bool = False


def _verify_secret(authorization: str | None, secret_query: str | None) -> None:
    expected = (os.getenv("AI_API_SECRET") or os.getenv("CRON_SECRET") or "").strip()
    if not expected:
        return
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()
    if bearer != expected and (secret_query or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/", response_class=HTMLResponse)
async def console_ui() -> HTMLResponse:
    if UI_INDEX_PATH.exists():
        return HTMLResponse(content=UI_INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>AI API Gateway</h1><p>UI file missing.</p>", status_code=404)


@app.get("/guide", response_class=HTMLResponse)
@app.get("/documentation", response_class=HTMLResponse)
async def developer_docs() -> HTMLResponse:
    if UI_DOCS_PATH.exists():
        return HTMLResponse(content=UI_DOCS_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>AI API Documentation</h1><p>Docs file missing.</p>", status_code=404)


@app.get("/health")
@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ai-api",
        "default_model": DEFAULT_KILO_MODEL,
        "providers_count": len(FREE_PROVIDERS),
    }


@app.get("/api/providers")
async def list_providers() -> dict[str, Any]:
    return {
        "providers": [
            {
                "id": p.id,
                "name": p.name,
                "chat_url": p.chat_url,
                "models_url": p.models_url,
                "default_model": p.default_model,
                "models_kind": p.models_kind,
                "keyless": True,
            }
            for p in FREE_PROVIDERS
        ]
    }


def _is_zero_price(val: Any) -> bool:
    if val is None:
        return False
    try:
        return float(val) == 0.0
    except (TypeError, ValueError):
        return False


def _classify_openai_model(p: ProviderConfig, m: dict[str, Any]) -> str:
    """Return 'free' for surely keyless/free models, or 'might_work' for suspicious/paid/gated ones."""
    mid = str(m["id"])
    low = mid.lower()
    if mid == p.default_model:
        return "free"
    if p.id == "kilo":
        pricing = m.get("pricing") or {}
        if ":free" in low or "/free" in low or (
            _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))
        ):
            return "free"
        return "might_work"
    if p.id == "blockrun":
        pricing = m.get("pricing") or {}
        if ":free" in low or "/free" in low or (
            _is_zero_price(pricing.get("input")) and _is_zero_price(pricing.get("output"))
        ):
            return "free"
        return "might_work"
    if p.id == "grexlabs":
        if ":free" in low or "/free" in low:
            return "free"
        return "might_work"
    if p.id == "llm7":
        mtype = m.get("model_type")
        if (mtype and mtype != "chat") or m.get("tier") == "pro":
            return "might_work"
        return "free"
    if p.id == "ovh":
        if any(k in low for k in ("stable-diffusion", "whisper", "bge-", "embed")):
            return "might_work"
        return "free"
    return "free"


def _parse_provider_models(p: ProviderConfig, payload: Any) -> list[dict[str, str]]:
    free_models: list[dict[str, str]] = []
    might_work: list[dict[str, str]] = []

    if p.models_kind == "openai" and isinstance(payload, dict):
        for m in payload.get("data") or []:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            mid = str(m["id"])
            tier = _classify_openai_model(p, m)
            entry = {"id": mid, "name": str(m.get("name") or mid), "tier": tier}
            if tier == "free":
                free_models.append(entry)
            else:
                might_work.append(entry)
    elif p.models_kind == "list" and isinstance(payload, list):
        for m in payload:
            if isinstance(m, dict):
                mid = m.get("name") or m.get("id")
                if mid:
                    desc = m.get("description") or mid
                    free_models.append({"id": str(mid), "name": str(desc), "tier": "free"})
    elif p.models_kind == "aihorde" and isinstance(payload, list):
        items = [m for m in payload if isinstance(m, dict) and m.get("name")]
        items.sort(key=lambda m: (m.get("count") or 0, m.get("performance") or 0), reverse=True)
        for m in items:
            mid = str(m["name"])
            workers = m.get("count", 0)
            tier = "free" if workers > 0 else "might_work"
            entry = {"id": mid, "name": f"{mid} ({workers} workers)", "tier": tier}
            if tier == "free":
                free_models.append(entry)
            else:
                might_work.append(entry)

    if p.default_model and p.default_model != "<worker-model>":
        idx = next((i for i, m in enumerate(free_models) if m["id"] == p.default_model), None)
        if idx is not None and idx > 0:
            free_models.insert(0, free_models.pop(idx))
        elif idx is None and (free_models or might_work):
            free_models.insert(0, {"id": p.default_model, "name": p.default_model, "tier": "free"})

    return free_models + might_work


@app.get("/api/models")
async def list_models(provider: str = Query(default="kilo")) -> dict[str, Any]:
    pid = provider.strip().lower()
    p = FREE_PROVIDERS_BY_ID.get(pid)
    if not p:
        raise HTTPException(status_code=404, detail=f"Unknown provider: {provider}")

    fallback = [{"id": p.default_model, "name": p.default_model, "tier": "free"}]
    if p.models_kind in ("docs", "text", "static") or not p.models_url:
        return {
            "provider": p.id,
            "name": p.name,
            "default_model": p.default_model,
            "models_url": p.models_url,
            "models": fallback,
            "free_models": fallback,
            "might_work_models": [],
        }

    warning: str | None = None
    models: list[dict[str, str]] = []
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.get(p.models_url)
            if resp.status_code == 200:
                models = _parse_provider_models(p, resp.json())
            else:
                warning = f"HTTP {resp.status_code} from {p.models_url}"
    except Exception as exc:
        warning = str(exc)

    if not models:
        models = fallback

    free_models = [m for m in models if m.get("tier") != "might_work"]
    might_work_models = [m for m in models if m.get("tier") == "might_work"]

    out: dict[str, Any] = {
        "provider": p.id,
        "name": p.name,
        "default_model": p.default_model,
        "models_url": p.models_url,
        "models": models,
        "free_models": free_models,
        "might_work_models": might_work_models,
    }
    if warning:
        out["warning"] = warning
    return out


@app.get("/v1/models")
async def openai_list_models(provider: str | None = Query(default=None)) -> dict[str, Any]:
    if provider:
        res = await list_models(provider=provider)
        return {
            "object": "list",
            "data": [
                {"id": m["id"], "object": "model", "owned_by": res["provider"]}
                for m in res["models"]
            ],
        }
    return {
        "object": "list",
        "data": [
            {"id": p.default_model, "object": "model", "owned_by": p.id}
            for p in FREE_PROVIDERS
        ],
    }


@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    authorization: str | None = Header(default=None),
    secret: str | None = Query(default=None),
) -> dict[str, Any]:
    _verify_secret(authorization, secret)

    messages: list[dict[str, Any]] = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})

    if req.messages:
        for m in req.messages:
            role = (m.get("role") or "user").strip()
            content = (m.get("content") or "").strip()
            if role in ("user", "assistant", "system") and content:
                messages.append({"role": role, "content": content})
    elif req.prompt and req.prompt.strip():
        messages.append({"role": "user", "content": req.prompt.strip()})
    else:
        raise HTTPException(status_code=400, detail="Either 'prompt' or 'messages' is required.")

    try:
        res = await ai_client.chat(
            messages,
            model=req.model,
            provider=req.provider,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AIClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "provider": res.provider,
        "model": res.model,
        "content": res.content or res.reasoning or "",
        "reasoning": res.reasoning,
        "usage": res.usage,
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(
    req: OpenAIChatRequest,
    authorization: str | None = Header(default=None),
    secret: str | None = Query(default=None),
) -> dict[str, Any]:
    _verify_secret(authorization, secret)
    if not req.messages:
        raise HTTPException(status_code=400, detail="'messages' is required.")

    try:
        res = await ai_client.chat(
            req.messages,
            model=req.model,
            provider=req.provider,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AIClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": res.model,
        "provider": res.provider,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": res.content or res.reasoning or "",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": res.usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
