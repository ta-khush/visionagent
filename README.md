# Robotics Research Agent

A production-ready research agent that acts as a curated **robotics guru**: it
fans out across several web search tools, reads what it finds, and synthesizes
cited answers to help drive a research effort.

```
┌─────────────────┐        SSE stream         ┌──────────────────────┐
│  web/  (Vercel) │ ───── POST /api/chat ────▶ │  agent/  (Railway)   │
│  Next.js chat UI│ ◀──── status/deltas ────── │  FastAPI + OpenAI SDK│
└─────────────────┘                            └──────────┬───────────┘
                                                          │ tools
                                        ┌─────────────────┼─────────────────┐
                                        ▼                 ▼                 ▼
                                 OpenAI web_search    arXiv API    Semantic Scholar
                                                          +  fetch_url (page reader)
```

## Layout

| Path | What it is |
|---|---|
| `agent/agent.py` | The whole agent: system prompt, 5 research tools, streaming tool loop (OpenAI Responses API) |
| `agent/server.py` | FastAPI wrapper — `POST /api/chat` streams SSE events, `GET /healthz` |
| `agent/railway.json` | Railway config-as-code (start command, healthcheck) |
| `web/` | Next.js 15 chat UI (streaming markdown, tool status, source pills) |

## Agent tools

1. **web_search** — OpenAI's built-in live web search (no extra API key)
2. **search_arxiv** — arXiv API, supports full arXiv query syntax
3. **search_semantic_scholar** — citation counts, TLDRs, venues
4. **get_paper** — deep-dive one paper incl. its most-cited references
5. **fetch_url** — read any web page as text

## Local development

Backend:

```bash
cd agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
uvicorn server:app --reload --port 8000
```

Quick smoke test without the server: `python agent.py "your question"`

Frontend (in a second terminal):

```bash
cd web
npm install
npm run dev            # uses NEXT_PUBLIC_API_URL, defaults to http://localhost:8000
```

## Deploying to prod (autodeploys on every push to `main`)

### Backend → Railway

1. [railway.app](https://railway.app) → **New Project → Deploy from GitHub repo** → pick this repo.
2. In the service **Settings → Root Directory**, set `agent`.
3. In **Variables**, add `OPENAI_API_KEY`. Optionally `OPENAI_MODEL`,
   `ALLOWED_ORIGINS` (set to your Vercel URL once you have it), `S2_API_KEY`.
4. **Settings → Networking → Generate Domain** to get the public API URL.

Railway reads `agent/railway.json` for the start command and healthcheck.
Every push to `main` that touches `agent/` triggers a rebuild + redeploy.

### Frontend → Vercel

1. [vercel.com](https://vercel.com) → **Add New Project** → import this repo.
2. Set **Root Directory** to `web` (framework auto-detects as Next.js).
3. Add env var `NEXT_PUBLIC_API_URL` = your Railway domain (e.g. `https://xxx.up.railway.app`).
4. Deploy. Every push to `main` autodeploys; PRs get preview deployments.

Then lock down CORS: set `ALLOWED_ORIGINS=https://your-app.vercel.app` on Railway.

## Configuration

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | agent | — | required |
| `OPENAI_MODEL` | agent | `gpt-5.1` | any Responses-API model with web_search support |
| `ALLOWED_ORIGINS` | agent | `*` | comma-separated CORS allowlist |
| `S2_API_KEY` | agent | — | optional, raises Semantic Scholar rate limits |
| `MAX_TOOL_ROUNDS` | agent | `8` | safety cap on tool-call loops |
| `NEXT_PUBLIC_API_URL` | web | `http://localhost:8000` | agent API base URL |
