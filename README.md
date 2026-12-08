# AI API — Free Keyless Multi-Provider Gateway

A lightweight FastAPI gateway (ready for Vercel or local hosting) that unifies **10 free keyless AI providers** plus **GPT-6** behind a single REST and OpenAI-compatible API, with an interactive web playground at `/`.

Interactive Swagger docs are also available at `/docs`.

---

## Base URL & Authentication

- **Local:** `http://localhost:8000`
- **Production:** `https://<your-deployment-domain>`

### Optional API Secret
If `AI_API_SECRET` (or `CRON_SECRET`) is set in environment variables, pass it on `POST /api/chat` and `POST /v1/chat/completions` using either:
- Header: `Authorization: Bearer <AI_API_SECRET>`
- Query param: `?secret=<AI_API_SECRET>`

If `AI_API_SECRET` is not set, all endpoints are open.

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web AI Playground & live cURL generator |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |
| `GET` | `/api/health` (or `/health`) | Service status and provider count |
| `GET` | `/api/providers` | List all configured providers and default models |
| `GET` | `/api/models?provider=<id>` | Fetch live available models for a provider |
| `POST` | `/api/chat` | Simple chat completion endpoint |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions endpoint |
| `GET` | `/v1/models` | OpenAI-compatible model listing |

---

### 1. `GET /api/health`

Check service health and number of configured providers.

```bash
curl https://<your-domain>/api/health
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "service": "ai-api",
  "default_model": "kilo-auto/free",
  "providers_count": 11
}
```

---

### 2. `GET /api/providers`

Returns all 11 supported providers, their default models, and upstream model-list URLs.

```bash
curl https://<your-domain>/api/providers
```

---

### 3. `GET /api/models?provider=<id>`

Fetches the live model list for a specific provider (defaults to `kilo`).

```bash
curl "https://<your-domain>/api/models?provider=llm7"
```

**Response (`200 OK`):**
```json
{
  "provider": "llm7",
  "name": "LLM7.io",
  "default_model": "gpt-oss:20b",
  "models_url": "https://api.llm7.io/v1/models",
  "models": [
    { "id": "gpt-oss:20b", "name": "gpt-oss:20b" }
  ]
}
```

---

### 4. `POST /api/chat`

Send either a single `prompt` or a `messages` array. Omit `provider` (or pass `"auto"`) to automatically fall back across providers if one fails.

**Request Body:**
| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | `string \| null` | `null` | Single user message (used if `messages` is omitted) |
| `messages` | `array \| null` | `null` | List of `{"role": "user" \| "assistant" \| "system", "content": "..."}` |
| `system_prompt` | `string \| null` | `"You are a helpful, concise AI assistant."` | Optional system instruction |
| `provider` | `string \| null` | `null` | Provider ID (see table below) or `"auto"` for fallback |
| `model` | `string` | `"kilo-auto/free"` | Model ID for the chosen provider |
| `max_tokens` | `integer` | `1024` | Max completion tokens (clamped to `32768`) |
| `temperature` | `float` | `0.7` | Sampling temperature |

**cURL Example (Auto Fallback):**
```bash
curl -X POST https://<your-domain>/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain quantum computing in 2 sentences."
  }'
```

**cURL Example (Specific Provider & Model):**
```bash
curl -X POST https://<your-domain>/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "gpt6",
    "model": "gpt-6",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

**Response (`200 OK`):**
```json
{
  "provider": "gpt6",
  "model": "gpt-6",
  "content": "Hello! How can I help you today?",
  "reasoning": null,
  "usage": null
}
```

---

### 5. `POST /v1/chat/completions` (OpenAI-Compatible)

Drop-in compatible with OpenAI SDKs and clients.

**cURL Example:**
```bash
curl -X POST https://<your-domain>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "ovh",
    "model": "gpt-oss-120b",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

**Python (`openai` SDK) Example:**
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-domain>/v1",
    api_key="not-needed",  # or your AI_API_SECRET
)

res = client.chat.completions.create(
    model="kilo-auto/free",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(res.choices[0].message.content)
```

**JavaScript (`fetch`) Example:**
```js
const res = await fetch("https://<your-domain>/api/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    provider: "pollinations",
    model: "openai-fast",
    prompt: "Hello!",
  }),
});
const data = await res.json();
console.log(data.content);
```

---

## Supported Providers

| `provider` ID | Name | Default Model | Model List |
|---|---|---|---|
| `kilo` | Kilo AI Gateway | `kilo-auto/free` | https://api.kilo.ai/api/gateway/models |
| `grexlabs` | GrexLabs | `auto:free` | https://api.grexlabs.in/v1/models |
| `blockrun` | BlockRun | `nvidia/nemotron-3-ultra-550b` | https://blockrun.ai/api/v1/models |
| `vireonix` | Vireonix | `auto` | https://api.vireonix.ai/docs |
| `jarvisclaw` | JarvisClaw | `auto/free` | https://api.jarvisclaw.ai/llms.txt |
| `pollinations` | Pollinations Classic | `openai-fast` | https://text.pollinations.ai/models |
| `ovh` | OVHcloud AI Endpoints | `gpt-oss-120b` | https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/models |
| `llm7` | LLM7.io | `gpt-oss:20b` | https://api.llm7.io/v1/models |
| `apillmfree` | API LLM Free | `free-ai` | https://api.apillmfree.com/v1/models |
| `aihorde` | AI Horde | `<worker-model>` (auto-picked) | https://aihorde.net/api/v2/status/models?type=text |
| `gpt6` | GPT-6 | `gpt-6` | Built-in |

---

## Run Locally

```bash
pip install -r requirements.txt
uvicorn api.index:app --host 0.0.0.0 --port 8000 --reload
```

## Deploy to Vercel

Push to GitHub and import into Vercel — `vercel.json` is preconfigured to route all paths to `api/index.py`.
