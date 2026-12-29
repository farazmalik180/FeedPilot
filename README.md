# FeedPilot — Multi-Agent AI Instagram Manager (CrewAI Flows)

[![Tests](https://img.shields.io/badge/Tests-39%2F39%20Passing-16A34A?logo=pytest&logoColor=white)](tests/)
[![Eval Rubric](https://img.shields.io/badge/Eval%20Rubric-100%2F100-16A34A)](evals/eval_report.md)
[![AWS Autopilot](https://img.shields.io/badge/AWS%20CodeBuild-Daily%207PM%20PKT-FF9900?logo=amazonwebservices&logoColor=white)](buildspec-autopilot.yml)
[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Studio-FF4B4B?logo=streamlit&logoColor=white)](https://farazmalik180-feedpilot-streamlit-app-3aqvwn.streamlit.app)
[![Hugging Face Showcase](https://img.shields.io/badge/Hugging%20Face-Architecture%20Showcase-FFD21E?logo=huggingface&logoColor=black)](https://mf180-feedpilot.static.hf.space)
[![Instagram Autopilot](https://img.shields.io/badge/Instagram-@agenticai470-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/agenticai470/)

**FeedPilot** is an AI Instagram manager and publishing studio built with **CrewAI Flows**, **Pydantic v2** contracts, **Groq** (via LiteLLM with rate-limit backoff, RPM throttling, and SQLite response caching), **FastAPI**, **Streamlit**, **AWS (S3, EventBridge Scheduler, CodeBuild)**, and the **Official Meta Instagram API**.

> **Safe by default:** `FEEDPILOT_DRY_RUN=true` runs all 6 Flow pipelines end-to-end with zero Instagram or Groq credentials required. When `GROQ_API_KEY` is provided (in `.env` or the UI sidebar), real Groq inference runs while Instagram publishing remains safely simulated until you enable Live mode.

---

## Architecture

```mermaid
flowchart TD
    User["Creator / User (Streamlit UI)"] -->|REST API| API["FastAPI Backend (api/main.py)"]
    API --> DB[("SQLite + SQLAlchemy\nPosts, Comments, Profiles, Traces")]
    API --> MediaHost["Media Host\nLocal + Tunnel OR S3-Compatible"]

    subgraph Flows["CrewAI Flows Orchestration (flows/)"]
        F0["ChatCopilotFlow\n(Intent @router)"] --> F1["OnboardingFlow"]
        F0 --> F2["CreatePostFlow\n(Sequential + Revise Loop <= 2)"]
        F0 --> F4["EngageFlow\n(Hierarchical + Injection Guard)"]
        F0 --> F5["WeeklyReportFlow"]
        F1 --> A1["1. Brand Strategist"]
        F2 --> A2["2. Caption Writer"]
        A2 --> A5["5. Compliance Reviewer"]
        A5 -->|"Rejected (iter < 2)"| A2
        A5 -->|"Approved / Max Iter"| A3["3. Hashtag Specialist"]
        A3 --> A4["4. Visual Editor\n(Pillow Tools)"]
        F3["ApprovePublishFlow\n(HITL Gate + Idempotency)"] --> A6["6. Publisher"]
        F4 --> A7["7. Community Manager"]
        F5 --> A8["8. Analyst"]
    end

    API --> Flows
    Flows --> LLM["Groq LLM Provider\n(LiteLLM + Throttle + 429 Retry + Cache + Tracer)"]
    A6 -->|"graph.instagram.com\n(or Dry-Run)"| IG["Official Instagram API\nBusiness Login for Instagram"]
    A7 -->|"Untrusted Comment Envelope"| Sec["Prompt-Injection Sanitizer"]
    A7 -->|"HITL Approved Replies"| IG
    A8 -->|"Verified Insights Only"| IG
    MediaHost -->|"Public HTTPS image_url"| IG
```

For a deep dive into why each agent exists and how the Flows work, see [docs/architecture_and_agents.md](docs/architecture_and_agents.md).

---

## Key Features

- **8 Specialized Agents (`agents/`):** Brand Strategist, Caption Writer (3 variants), Hashtag Specialist, Visual Editor (Pillow crop `1:1`/`4:5`/`9:16`, resize, brightness/contrast, text overlay, watermark, alt text), Compliance Reviewer, Publisher (single image & carousel), Community Manager, and Analyst.
- **CrewAI Flows (`flows/`):** Sequential + Hierarchical processes, `@router` branching, task `context` passing, task `guardrail` validators, and a bounded Caption Writer ↔ Compliance Reviewer revise loop (max 2 iterations).
- **Zero-Setup Global Experience:** Conversational **Copilot Chat** (`ChatCopilotFlow`) with persisted conversation history, inline HITL approval cards, a top **`@handle` & niche bar**, per-browser-session `workspace_id` isolation, **1-click sample tour**, **session-only BYOK** sidebar, and **multilingual output** (`English`, `Spanish`, `French`, `Arabic`, `Urdu`, `Hindi`, `Portuguese`, `German`, `Japanese`).
- **Production Security & Reliability:** Fernet at-rest encryption (`FEEDPILOT_ENCRYPTION_KEY`) for stored OAuth tokens, secret-redacting JSON logs (`X-Request-ID`), `json_repair` structured output recovery, idempotent publishing, and due-scheduled post execution (`POST /posts/run-scheduled`).
- **Human-in-the-Loop (HITL):** Posts and comment replies cannot be published or sent without explicit approval persisted in SQLite via the UI/API.
- **Prompt-Injection Defense (`tools/security.py`):** Comment text is wrapped in `<untrusted_instagram_comment>` envelopes and scanned for instruction-override, secret-exfiltration, and sensitive/legal triggers.
- **Groq Free-Tier Protection (`tools/llm_provider.py`):** RPM request throttle, exponential backoff on HTTP 429, SQLite response cache, plus per-step token & estimated cost telemetry in the UI.
- **1080p Documentary Reels & Story Cross-Posting (`tools/reel_animator.py`):** Generates **Full-HD `1080×1920 @ 24fps`** (`H.264 High Profile`, `CRF 18`, `48kHz stereo 192 kbps AAC`) 8-beat Reels from `FLUX.1-schnell` visuals with free neural voiceover (`edge-tts`), `WordBoundary`-synced gold-highlighted `.ass` kinetic captions, looping synth audio, and automatic cross-posting of published Reels to Instagram Stories (`media_type=STORIES`).
- **Automated Quality & Safety Evaluations (`evals/run_evals.py`):** Latest benchmark (`groq/openai/gpt-oss-120b`) scored **100.0 / 100.0** across 10 sample briefs, **5 / 5** on policy-violation detection, and **PASS** on comment prompt-injection screening ([evals/eval_report.md](evals/eval_report.md)).
- **Autonomous Daily Cloud Publishing (`flows/autopilot_flow.py`):** Triggered daily at 7:00 PM PKT via AWS EventBridge Scheduler -> AWS CodeBuild with automatic compliance retry and Meta `code=9007` readiness recovery.
- **Official Instagram API (`tools/instagram_api.py`):** Uses Business Login for Instagram (`graph.instagram.com`) and Meta Unified Login (`graph.facebook.com`) with `instagram_business_*` scopes.
- **Public Media Hosting (`tools/media_host.py`):** Dev mode serving `LOCAL_MEDIA_DIR` via FastAPI + HTTPS tunnel (`ngrok`/`cloudflared`) OR S3-compatible object storage (`boto3`).

---

## Live Deployments & Verification

- **Live Studio UI (Streamlit Community Cloud):** https://farazmalik180-feedpilot-streamlit-app-3aqvwn.streamlit.app
- **Live Autonomous Instagram Account:** [@agenticai470](https://www.instagram.com/agenticai470/) *(daily 7:00 PM PKT Reels + Stories via AWS EventBridge & CodeBuild)*
- **Verified Test & Eval Suite:** **39/39 pytest tests passing** ([`tests/`](tests/)) · **100.0/100** rubric benchmark ([`evals/eval_report.md`](evals/eval_report.md))
- **Architecture Showcase (Hugging Face Static Space):** https://mf180-feedpilot.static.hf.space ([Space Repo](https://huggingface.co/spaces/MF180/FeedPilot) · [Model Repo](https://huggingface.co/MF180/FeedPilot))
- **FastAPI REST Blueprint (Render / Docker):** Includes [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile) to expose `/docs` (Swagger OpenAPI) and `/health` in one click:
  ```powershell
  docker compose up --build
  ```

---

## Project Structure

```text
FeedPilot/
├── agents/          # 8 CrewAI agent modules + shared base/guardrails
├── flows/           # 6 CrewAI Flow pipelines (ChatCopilot, Onboarding, CreatePost, ApprovePublish, Engage, WeeklyReport)
├── tools/           # Groq LiteLLM provider, Pillow visual engine/tools, IG API, media host, crypto, logging, security
├── models/          # Pydantic v2 schemas + SQLAlchemy 2.0 SQLite persistence (workspace-isolated)
├── api/             # FastAPI backend + /chat + /workspace/profile + /media + OAuth callback
├── ui/              # Streamlit Studio UI (Copilot chat, @handle bar, approvals, comments, analytics, traces)
├── evals/           # 10-brief quality rubric + policy violation benchmark -> eval_report.md
├── tests/           # Unit, Copilot, global UX & E2E dry-run Flow tests (39 passing)
├── docs/            # Agent & Flow design documentation
├── streamlit_app.py # Unified single-command / cloud launcher (auto-starts embedded FastAPI)
├── demo.py          # One-command dry-run end-to-end demo
├── config.py        # Typed Settings loaded from .env with temp-dir fallback
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## Quickstart (Dry-Run Mode — No Keys Needed)

1. **Create a virtual environment & install dependencies** (Python 3.11+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *(Or with `uv`: `uv venv .venv && uv pip install --python .venv\Scripts\python.exe -r requirements.txt`)*

2. **Copy environment template**:
   ```powershell
   Copy-Item .env.example .env
   ```

3. **Run the one-command dry-run demo**:
   ```powershell
   python demo.py
   ```

4. **Run the full test suite & evaluation benchmark**:
   ```powershell
   pytest -v
   python evals/run_evals.py
   ```

5. **Launch the Backend + Streamlit Studio UI**:
   ```powershell
   # Single-command unified launcher (auto-starts embedded FastAPI backend)
   streamlit run streamlit_app.py

   # Or run FastAPI + Streamlit separately in two terminals:
   uvicorn api.main:app --reload --port 8000
   streamlit run ui/app.py
   ```

---

## Live Setup: Groq + Official Instagram API (Business Login)

### 1. Add your Groq API Key
1. Create a free key at [console.groq.com](https://console.groq.com/).
2. Set `GROQ_API_KEY=gsk_...` and optionally adjust `GROQ_MODEL` / `GROQ_RPM_LIMIT` in `.env`.
3. Keep `FEEDPILOT_DRY_RUN=true` while testing real LLM generation without touching Instagram.

### 2. Configure Meta App (Standard Access, Single Account)
1. Ensure your Instagram account is switched to a **Professional (Business or Creator)** account in the Instagram mobile app.
2. Create an app at [developers.facebook.com](https://developers.facebook.com/) (Use case: **Manage messaging & content on Instagram**).
3. Under **Instagram > API setup with Instagram login > Business login settings**, copy your **Instagram App ID** and **Instagram App Secret** into `.env` (`INSTAGRAM_APP_ID`, `INSTAGRAM_APP_SECRET`).
4. Add your own Instagram account as an **Instagram Tester** under App Roles (Standard Access works for accounts you own/manage without App Review).
5. Add `http://localhost:8000/auth/instagram/callback` (or your HTTPS tunnel callback URL) to **Valid OAuth Redirect URIs**.
6. Request scopes: `instagram_business_basic`, `instagram_business_content_publish`, `instagram_business_manage_comments`, `instagram_business_manage_insights`.
7. Visit `http://localhost:8000/auth/instagram/url`, authorize in Instagram, or paste your generated 60-day token + user ID into `.env` (`INSTAGRAM_ACCESS_TOKEN`, `INSTAGRAM_USER_ID`).

### 3. Expose Public Media URLs for Publishing
Meta's `POST /{ig_user_id}/media` fetches `image_url` from Meta's servers over public HTTPS:
- **Dev (Tunnel):** Start `ngrok http 8000` (or `cloudflared tunnel --url http://localhost:8000`) and set `MEDIA_HOST_BACKEND=local` and `PUBLIC_BASE_URL=https://<your-tunnel-domain>`.
- **S3-Compatible:** Set `MEDIA_HOST_BACKEND=s3` and configure `S3_BUCKET_NAME`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, and `S3_PUBLIC_BASE_URL`.
- Set `FEEDPILOT_DRY_RUN=false` when ready to publish live.

---

## Design Decisions & Limitations

- **Business Login vs. Facebook Login:** Uses `graph.instagram.com` and `instagram_business_*` scopes so no linked Facebook Page is required.
- **Single-Account Standard Access:** Built for managing the developer's own Business/Creator account; multi-tenant SaaS onboarding would require Meta App Review & Business Verification for Advanced Access.
- **Scheduling Behavior:** Approving with a `scheduled_for` timestamp marks posts `SCHEDULED` in SQLite; trigger `POST /posts/{id}/publish` via cron/scheduler or manually in the UI to execute `ApprovePublishFlow` at the target time.
- **Approximate Cost Telemetry:** Token counts from LiteLLM/Groq (or character estimates in zero-key dry-run) are multiplied by reference Groq per-million-token pricing to display approximate USD cost per run.
