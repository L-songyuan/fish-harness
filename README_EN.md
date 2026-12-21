# FishHarness

[![Release](https://img.shields.io/github/v/release/bianwuqiong/fish-harness)](https://github.com/bianwuqiong/fish-harness/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/bianwuqiong/fish-harness/ci.yml?label=CI)](https://github.com/bianwuqiong/fish-harness/actions/workflows/ci.yml)
[![Discussions](https://img.shields.io/github/discussions/bianwuqiong/fish-harness)](https://github.com/bianwuqiong/fish-harness/discussions)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![Protocol](https://img.shields.io/badge/Protocol-OneBot_v11-00A8E8.svg)](https://github.com/botuniverse/onebot-11)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1_Native-6366F1.svg)](https://api-docs.deepseek.com/)

[简体中文](./README.md) | **English**

**DeepSeek-V4.1 native single-brain social agent harness for OneBot v11 / QQ — leave fragmented `Planner → Replyer` pipelines behind with a minimal, high-KV-cache runtime built for modern reasoning and multimodal models.**

---

## Why FishHarness?

Legacy QQ and social bot frameworks were designed for an era of weak-reasoning small models and rigid external orchestration, pushing every message through a bloated split-brain pipeline (`Planner → Intent Router → Memory Rewriter → VLM Captioner → Replyer → Style Rewriter → Background Summarizer`). With the rise of modern models featuring native reasoning, native vision, and native parallel tool calling—such as DeepSeek-V4.1—that legacy architecture becomes the primary bottleneck:

1. **Catastrophic Token and KV-Cache Waste (85%+ redundant overhead)**: Each turn fragments into 6–12 LLM calls that share no common prefix, while dynamically splicing timestamps, random examples, and persona patches into the System Prompt repeatedly breaks server-side Disk KV-Cache.
2. **Crippled Chain-of-Thought and Multimodal Understanding**: `reasoning_content` is dropped between multi-turn tool calls, and images or animated stickers get compressed into a single-sentence VLM caption, turning native vision and reasoning models into blind game-of-telephone callers.
3. **Fragile Group Concurrency and Social Boundaries**: Rapid-fire messages trigger duplicate replies, scrambled context, or even infinite `@`-mention feedback loops between multiple bots in the same group.
4. **Black-Box Observability**: Debugging issues requires digging through scrolling logs with no unified view of per-turn KV-Cache hit rates, reasoning chains, parallel tool latencies, or delivery receipts.

**FishHarness takes a direct approach**: keep deterministic orchestration complexity in the host harness layer, and hand genuine reasoning, visual inspection, retrieval, and expression to a **single modern LLM with a byte-frozen prompt prefix**.

---

## Architecture

```mermaid
flowchart LR
    OB["OneBot v11 Gateway\n(NapCat WS / Media & GIF Storyboard / ASR)"] --> PG

    subgraph SQEQ["Codex-Style SQ / EQ Runtime"]
        PG["Zero-LLM Pre-Gate\n(Peer-Bot Isolation & Rate Budget)"]
        DB["Adaptive Debounce\n& Turn Preemption / Steering"]
        EQ["Async EQ Delivery Worker\n(Human-Paced Bubbles & Long-Reply Forward Cards)"]
        PG --> DB
    end

    DB --> LOOP

    subgraph BRAIN["Single-Brain SessionEvent / Surface Loop"]
        EV["Append-Only SessionEvent Log\n(SQLite + Externalized Media)"]
        SF["Token-0 Frozen Surface Projector\n(Static Prompt + Reasoning Replay)"]
        LOOP["AgentLoop\n(DeepSeek-V4.1 / OpenAI-Compatible)"]
        EV --> SF --> LOOP
    end

    subgraph TOOLS["Static Frozen ToolRegistry & Background"]
        PAR["Parallel Read-Only Tools\n(Memory FTS5+Cosine / Web Search & Fetch / Vision)"]
        ACT["Serial Terminal Actions\n(Reply / Emoji / Voice / ImageGen)"]
        SUB["Isolated High-Effort Subagent\n(Read-Only Deep Research)"]
        SLP["Sleep-Time Consolidation Daemon\n(Idle Window -> Episodes, Claims, Compaction)"]
    end

    LOOP <--> PAR
    LOOP --> ACT --> EQ --> OB
    LOOP <--> SUB
    EV -. "Idle >= 5m (0% FG Latency)" .-> SLP

    LOOP -. "SSE TraceEventBus" .-> GUI["Local 7-Tab Web GUI\n(FastAPI 127.0.0.1:18002\nDashboard / Traces / Memory / Emojis / Sandbox / Insights / System)"]
```

---

### When Someone Else Replies in Group Chat

In ordinary group chats, another member may answer the question while the bot is still looking up information. If a potentially related human message has already passed the Pre-Gate and entered the queue, the bot yields the current turn before the next inference step or before executing a pure reply action (shown as `superseded` in Traces). The next turn sees the original question, any completed read-only tool results, and the new message, and decides on its own whether to add context, correct something, or stay silent. Unexecuted drafts never enter chat history, and the turn's ambient reply budget is refunded.

Yielding happens at most once in a row. Direct prompts (`@`-mentions, quoting the bot, or calling it by name), private chats, and turns that have already executed write operations proceed unchanged. Context-only messages do not trigger re-evaluation and cannot serve as authorization for pinning memories or generating images in that turn. Messages that have already started sending are not recalled.

### Following a conversation

Explicit replies and mentions in a separate thread can wait without interrupting the current answer. A single-character nickname such as 鱼 is recognized in direct calls like “鱼，你怎么看”, while “今晚吃烤鱼” follows ordinary chat rules. Short follow-up bubbles generally arrive sooner, within the configured delay range.

After the bot delivers an unsolicited question, the intended speaker can answer once within the existing cooldown without an @. Consecutive messages in that burst stay together. The normal quota, pause, peer isolation and tool permissions still apply. The optional `emit_reply.await_reply_to` identifies a human message in the current batch. A short final question with one clear addressee also qualifies.

### Recalls and conversational boundaries

- **Recalls**. [OneBot v11 recall notices](https://github.com/botuniverse/onebot-11/blob/master/event/notice.md) are scoped to the session, original author and message ID. A notice alone never wakes the model. It removes queued input and quoted previews, stops affected inference or unsent bubbles, and keeps other messages in an uncommitted batch. After a committed read, remaining requests can resume once with the revised history. It cannot undo writes, retract requests already sent to the gateway or cancel a separate reminder.
- **Retention**. Append-only recall marks filter subsequent active history, cues, new consolidation and mined replay cases. New summaries carry source IDs and are omitted as a whole after a matching recall. Old summaries without source IDs can still appear. The raw log, existing traces, prior memories, cached files and data already sent to an external model remain. Recalls do not identify text independently copied by other people.
- **Giving someone space**. A member can ask the bot to let them finish. The model may choose `stay_silent(give_space_to_msg_id=...)` on a live group turn. That speaker's ordinary messages become background for up to five minutes. A direct call, mention, reply to the bot or withdrawal of the request ends this process-local pause. It does not affect other members, posting permissions or reminders.
- **Duplicate events**. After successful dispatch, the gateway remembers up to 4,096 valid IDs keyed by chat and author. The window is ten minutes or the stale-message threshold, whichever is longer. Ordinary deduplication does not survive process restarts or eviction. Successfully sent bot messages populate the chat's quote cache. A rendered member name in an @ segment does not count as a typed call to the bot.
- **Streams and tools**. Compatible providers should return a valid `finish_reason` or `[DONE]`. Missing termination, malformed events and truncated tool batches are errors. Independent reads can still run concurrently. Serial calls after a successful terminal action receive `skipped_after_terminal` without running.

### Shared history and memory scope

- Consolidation and compaction use incoming messages and delivery receipts. Drafts, previews, failed sends and reasoning are excluded. Old sent receipts may only have previews. The background worker advances in whole turns and labels omissions within an oversized turn.
- Set `[engine].conversation_cues_enabled` to `false` to disable both cues below. They are on by default. With `stay_silent.revisit_msg_id`, a short update can resurface once when the same member speaks again after 30 minutes and within seven days, including direct mentions and replies addressed only to the bot. With `emit_reply.remember_keyword`, a literal keyword from a short, delivered reply can recall the original wording in that group for 30 days.
- Automatic retries start after 60 seconds and double up to one hour per session and stage. Failed consolidation leaves its cursor unchanged and does not prevent compaction. Manual runs bypass the delay and restarting resets it.
- The runtime looks at up to 64 recent conversation cue notes in the session and shows at most two cues per turn. Time limits govern recall. Notes remain in the event log. A cue cannot wake the bot, schedule work or authorize tools. Traces show the number of cues provided.
- **Upgrade**. Back up your data directory before upgrading. Startup adds a session profile table, administrative view and indexes while keeping existing data. Inference uses only profiles, aliases, memories and paged tool results in the current chat, including legacy `scope=all` requests. Unscoped legacy profiles and manual overrides stay available to administrators. Legacy aliases stored under numeric group IDs require a matching profile in that group. Explicit global pins are searchable across chats and cannot be retracted from an ordinary chat. Existing chat histories and summaries are preserved.

## Anonymized Production Benchmark

The metrics below come from an anonymized comparison over continuous multi-user group chats and private messages (legacy split-brain multi-stage pipeline vs. FishHarness single-brain architecture):

| Dimension | Legacy Split-Brain Pipeline | FishHarness Single-Brain Architecture | Improvement / Change |
| --- | --- | --- | --- |
| **Average LLM calls per turn** | `8.56` calls / turn | **`1.14` calls / turn** | **86.7% reduction** |
| **Warm-session KV-Cache hit rate** | `< 15%` (prompt reset at every stage) | **`85% – 92%`** (Token-0 frozen prefix + Append-Only log) | **Significantly lower inference latency & cost** |
| **Multi-turn reasoning continuity** | Chain-of-thought lost after tool calls | **Full `reasoning_content` replay** | Major boost in complex multi-step consistency |
| **Multimodal & long-image / GIF understanding** | Extra VLM caption hop (loses details) or whole image squashed | **Native vision + `<=8`-frame MSE animated storyboards + auto-overlap long-image tiling & lossless original `crop_zoom`** | Directly reads GIF/WebP/APNG motion and tiny text in long screenshots, with cross-turn lossless zoom |
| **Read-only tool concurrency** | Sequential one-by-one execution | **`asyncio.gather` parallel dispatch** (write actions strictly serialized) | Multi-search or memory + emoji lookup finishes in one round |
| **Peer-bot loop prevention** | Relies on soft prompt rules | **Deterministic 0-LLM Pre-Gate + host outbound filter** | `0` LLM cost, completely eliminates bot-to-bot reply loops |
| **Anti-spam for long replies, code & tables** | Floods chat with multi-bubble text or broken tables | **Automatic merged forward cards** (long replies, code blocks, and Markdown tables collapse cleanly with intact formatting; supports explicit `as_forward` and automatic bubble fallback on error) | Technical answers, code, and tables stay tidy in a single card |
| **Long-term memory consolidation overhead** | Blocking foreground extraction | **`Sleep-Time` background consolidation during idle windows** | **`0%` added foreground latency** |

---

## 5-Minute Quickstart

### Prerequisites
- **Python 3.12+**
- Any **OneBot v11** protocol implementation (recommended: [NapCatQQ](https://github.com/NapNeko/NapCatQQ) with Forward WebSocket enabled) — optional if you only want to try the Web GUI and Sandbox!
- A DeepSeek API Key or any OpenAI-compatible reasoning/multimodal endpoint

### 1. Install FishHarness

#### Option A (Recommended Stable — Install from GitHub Releases)

Download the latest stable `.whl` package directly from [GitHub Releases](https://github.com/bianwuqiong/fish-harness/releases) (accompanied by `SHA256SUMS.txt` checksums):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install fish_harness-*.whl
```

Or check out a specific release tag via Git (for example `v0.4.1`):

```bash
git clone --branch v0.4.1 https://github.com/bianwuqiong/fish-harness.git
cd fish-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e .

# Upgrade to a newer stable release tag later:
git fetch --tags && git checkout <tag> && pip install -e .
```

#### Option B (Track Latest Development Branch `main`)

If you want to test the latest commits on `main` or contribute to development:

```bash
git clone https://github.com/bianwuqiong/fish-harness.git
cd fish-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e .

# Upgrade to the latest commits on main later:
git pull && pip install -e .
```

### 2. Initialize Configuration & Secrets

```bash
fish-harness init --output config.toml
cp .env.example .env
```

Edit `.env` and fill in your primary chat model API key and OneBot token:

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
ONEBOT_ACCESS_TOKEN=your-onebot-access-token
```

Edit `config.toml` and update the core `[bot]` and `[onebot]` settings:

```toml
[bot]
bot_qq = "100001"               # Bot QQ ID (verified against OneBot get_login_info on startup)
owner_qq = "200001"             # Owner QQ ID
nickname = "FishBot"
allowed_group_ids = ["300001"]  # Group allowlist

[onebot]
ws_url = "ws://127.0.0.1:3001"  # NapCat Forward WebSocket URL
outbound_enabled = false        # Defaults to Shadow mode — never sends messages accidentally
```

**Upgrade Note** — By default, group chats only send messages emitted via explicit reply tools (`emit_reply`, etc.). Without a tool call, a model's plain text output may contain unformatted drafts. You can configure `plain_text_fallback` under `[engine]`:

| Value | When Plain-Text Fallback Is Allowed |
| --- | --- |
| `"private"` (default) | Private chats only; also applied when omitted from older configs |
| `"off"` | Require explicit reply tools across all sessions |
| `"all"` | Both group and private chats, intended for models that rely on plain text. Untargeted drafts may also be sent |

When fallback is enabled, responses containing internal context or thinking tags, or content that was explicitly truncated or filtered, are blocked in full. `stay_silent_fallback_blocked` in **Traces** records the reason without retrying, and still consumes group ambient reply budget to prevent models that skip tools from spinning endlessly. Test whether your model invokes `emit_reply` in the **Sandbox** first.

### 3. Configure NapCat OneBot v11 (Forward WebSocket)

In the NapCat WebUI network settings, add a **WebSocket Server (Forward WS)**:
- Listen host: `127.0.0.1`, port: `3001`
- Token: matches `ONEBOT_ACCESS_TOKEN` in `.env`
- Enable heartbeat (`30000ms` recommended)

### 4. Start in Shadow Mode & Open the Local Web GUI

```bash
# Connect to OneBot while blocking all outbound messages (recommended first run)
fish-harness run --config config.toml --shadow

# Or run completely offline without OneBot to explore the Web GUI and Sandbox
fish-harness run --config config.toml --shadow --no-onebot
```

Open **`http://127.0.0.1:18002`** in your browser to test chat, vision, tool calls, and reasoning chains in the **Sandbox** tab, and inspect KV-Cache hit rates and bubble previews in the **Traces** tab.

### 5. Switch to Live Mode After Verification

Once the Web GUI header shows OneBot connected and `login_verified` passed, you can switch to live delivery in either way:
- Start from the CLI with `--live`: `fish-harness run --config config.toml --live`
- Or click the **Shadow / Live** toggle in the Web GUI sidebar (protected by a double-confirmation dialog)

After switching to Live, any turn that already started inference in Shadow mode still produces previews only.

### Docker Deployment (Optional)

```bash
cp config.example.toml config.toml
cp .env.example .env
# Edit config.toml (to connect to NapCat on the host, set ws_url = "ws://host.docker.internal:3001")
docker compose up -d --build

# Pull new code and rebuild the image when upgrading later:
git pull && docker compose up -d --build
```

The container starts in safe `--shadow` mode by default, binds the Web GUI exclusively to `127.0.0.1:18002` on the host, and persists data under `./data` (`docker-compose.yml` uses local `build: .`, so upgrades require rebuilding via `git pull && docker compose up -d --build`).

---

## Built-in 7-Tab Web GUI & Interactive Sandbox

**Optional Config Editor (Disabled by Default)** — Set `FISH_GUI_EDIT_TOKEN` (at least 32 characters; generate one separately with `python -c "import secrets; print(secrets.token_urlsafe(32))"`—never reuse a model API key) in the service process environment. It is only exposed when listening on a loopback address and backed by a real TOML config file. Access it locally or over an SSH tunnel; never expose it behind a public reverse proxy. Putting this variable in the project `.env` alone does not automatically export it to the process environment.

Open **System → Chat Model & Persona**, enter your admin token, and load the config file. You can edit the primary chat model, Base URL, API key, and persona. The persona limit has been raised from 320 to 8192 characters; legacy patch markers are still stripped on load, and if stripping alters the text the editor refuses to save—review existing long personas before upgrading. Leaving the API key blank keeps the existing value; changing the Base URL requires specifying a new API key and using HTTPS. New API keys are written to the TOML file in plaintext (which takes precedence over environment variables—never commit your config file). Saving requires a writable parent directory and file replacement support (read-only single-file bind mounts are not supported). Restart the service after saving; the active runtime snapshot keeps previous values until restart.

**Optional Restart Button** — Intended only for `run` services managed by systemd. Confirm your unit sets `Restart=on-failure` or `Restart=always` and restarts on exit code `75`, then set `FISH_GUI_RESTART=systemd` in the service process environment. Never enable this without automatic service recovery, or the process will stay offline after exiting. After saving changes, re-enter the token and confirm the restart: FishHarness validates the config, shuts down cleanly, and exits with code `75`, while the page refreshes once the new instance comes up. In-flight messages may be interrupted.

FishHarness ships a dark-mode real-time console with zero external frontend build dependencies (listening on `http://127.0.0.1:18002` by default; all config APIs and logs automatically scrub secrets and never return raw keys):

| Tab | Core Capabilities |
| --- | --- |
| **Dashboard** | Live online status, OneBot connection & account-consistency lock, concurrency slots & `429` cooldown telemetry, pending scheduled task count badge, KV-Cache hit rate / TTFT / average LLM calls per turn charts, and one-click Shadow/Live toggle |
| **Traces** | Real-time per-turn `TurnTrace` stream via **SSE (`/api/traces/stream`)** with expandable full `reasoning_content` chains, parallel tool arguments & durations, bubble previews, and delivery receipts |
| **Memory** | Manage 3-tier memory: L1 precision pinned rules (`pinned_facts` CRUD), L2/L3 hybrid search entries (FTS5 + NumPy Cosine), person profiles & aliases, Episode summaries, and manual Sleep-Time trigger |
| **Emojis** | Sticker/emoji gallery preview with perceptual/content fingerprint deduplication and one-click register / unregister / disable controls |
| **Sandbox** | **Guaranteed dry-run simulator (never sends real QQ messages)**: switch freely between private and group chats, impersonate owner / member / peer-bot identities, quote messages, and upload images to test multimodal & tool chains |
| **Insights** | **Zero-LLM automated diagnostics dashboard**: 0–100 / A–D health grade, 8-stage latency waterfall (p50/p95), Pre-Gate funnel, KV-Cache cliff attribution (click `trace_id` to jump directly to Traces), tool health & concurrency stats, prioritized P0/P1/P2 recommendations, and one-click anonymized regression export (`.json`) |
| **System** | Version & update card (one-click manual check), Scheduled Tasks management & dry-run test card, redacted config viewer (`/api/config`), OneBot heartbeat & reconnect diagnostics, and Sleep-Time daemon status & manual trigger |

---

## Provider & Search Backend Compatibility

### LLM & Multimodal Backends

| Module | Config Section | Compatible Services | Notes |
| --- | --- | --- | --- |
| **Primary Chat / Vision / Reasoning** | `[chat]` | **DeepSeek Official API** (`api.deepseek.com/v1`), OpenAI-compatible gateways, SiliconFlow, self-hosted **vLLM / SGLang** | Supports custom `effort_map`, `send_reasoning_effort`, optional client-side concurrency control `max_concurrency` (unlimited by default), and `no_proxy_hosts` |
| **Vector Retrieval (Optional)** | `[embedding]` | OpenAI `/embeddings`, SiliconFlow (e.g. Qwen3-Embedding / BGE), vLLM / Ollama compatible endpoints | Disabled by default; **gracefully degrades to pure SQLite FTS5** when no key is configured; when enabled, runs hybrid FTS5 + in-memory NumPy Float32 cosine search (`<5ms`) |
| **Speech Recognition ASR (Optional)** | `[asr]` | OpenAI `/audio/transcriptions` and compatible endpoints (Whisper / SenseVoice / FunAudio, etc.) | Automatically transcribes QQ voice messages into turn context |
| **Text-to-Speech TTS (Optional)** | `[tts]` | OpenAI `/audio/speech` (`provider = "openai"`) or MiMo TTS (`provider = "mimo"`) | Powers the `send_voice` terminal action to send voice messages |
| **Image Generation (Optional)** | `[image_gen]` | Any OpenAI-compatible `/images/generations` endpoint | Supports both `b64_json` and SSRF-validated `url` responses |

### Optional Concurrency Limiting

Rate-limiting behavior differs widely across LLM providers, so FishHarness disables client-side concurrency caps by default (`max_concurrency = 0` or omitted) and lets you opt in only when protecting strict fixed-slot quotas:

| Service Type | Recommended Config | Behavior |
| --- | --- | --- |
| **DeepSeek Official API / OpenRouter / Self-Hosted vLLM & SGLang** | Keep default `max_concurrency = 0` (or omit) | No artificial client-side queuing; maximizes parallel throughput while still applying `2–5s` jittered backoff on occasional `HTTP 429` |
| **Concurrency-Capped Relays / Fixed-Slot Plans / Shared Team Keys** | Set `max_concurrency = N` explicitly (e.g., `3`) | Enables a **shared origin + API-key concurrency bucket** across Chat / Embedding / ImageGen, **foreground-priority / background-yielding** scheduling, and slot-releasing `429` backoff |

```toml
[chat]
# Unlimited concurrency by default (best for official APIs / OpenRouter / self-hosted servers):
max_concurrency = 0
shadow_max_concurrency = 0

# For strictly concurrency-capped relays/plans (e.g., 3 concurrent requests per key), set a positive integer:
# max_concurrency = 3
# shadow_max_concurrency = 1  # When 0/omitted and max_concurrency > 0, falls back to 1 slot to avoid starving a live peer
```

### Web Search & Fetch (`[web_search]`)

Built-in `httpx`-based **SSRF-safe fetcher** (resolves DNS then pins public IP addresses, blocks loopback/private/link-local targets, enforces per-host `max_per_host` throttling) supporting 7 search backends, structured `SearchBackendError` codes, and a `300s` cooldown circuit breaker (`provider = "auto"` tries `tavily → exa → searxng → edge (when enabled) → yahoo → so360 → duckduckgo` in order; specifying a `provider` puts it first while keeping automatic fallbacks):

| Provider | Required Config | Highlights |
| --- | --- | --- |
| **`tavily`** | `TAVILY_API_KEY` | Structured agent-oriented search snippets |
| **`exa`** | `EXA_API_KEY` (optional) | Uses Exa API when keyed; falls back to zero-config Exa MCP when unkeyed |
| **`searxng`** | `SEARXNG_URL` | Self-hosted metasearch engine with full privacy and no third-party quotas |
| **`edge`** | `browser_enabled = true` (opt-in) | **Zero-extra-dependency isolated local Edge/Chrome CDP bridge**: drives Bing search and dynamic JS rendering; disabled by default for headless containers |
| **`yahoo`** | No key required | Keyless Yahoo Search HTML fallback (unwraps real destination URLs) |
| **`so360`** | No key required | Keyless 360 Search (`so.com`) HTML fallback (friendly for Chinese queries) |
| **`duckduckgo`** | No key required | Keyless DuckDuckGo HTML fallback |

- **Cooldown Circuit Breaker & Observable Errors**: When any backend hits `HTTP 429` or an anti-bot challenge, FishHarness records a structured `SearchBackendError` and places that engine in cooldown (`300s` by default), causing subsequent `auto` calls to skip it; if all engines fail, per-engine error codes are surfaced for clear debugging.
- **Isolated Local Browser Bridge (Optional `LocalBrowserBridge`)**: `browser_enabled` defaults to `false`. When enabled on desktop systems, it reuses locally installed Microsoft Edge / Chrome with existing `httpx`/`websockets` (no Playwright or browser extensions required), launches an isolated `<data_dir>/browser-search-profile` directory (never touching personal browsing history or cookies), enforces temporary tab limits (`browser_max_tabs = 2`), auto-exits when idle (`browser_idle_shutdown_s = 180.0`), supports `web_fetch(render_js=true)` and JS-placeholder fallback rendering, and enforces SSRF public-IP checks plus a `64` subresource cap per page via CDP `Fetch.requestPaused`.

```toml
[web_search]
enabled = true
provider = "edge"               # Default "auto"; set "edge" after enabling the isolated browser on desktop
browser_enabled = true          # Default false (keep false on headless servers / Docker)
# browser_executable = ""       # Leave blank to auto-detect local Edge / Chrome
browser_idle_shutdown_s = 180.0 # Shut down idle browser process after 180s
browser_max_tabs = 2
# proxy = "http://127.0.0.1:7890"
```

---

## Optional: Legacy MaiBot Migration & Offline Replay CLI

If you previously ran legacy MaiBot, the built-in CLI can import existing memories, person profiles, aliases, and emojis into FishHarness's SQLite database and export anonymized datasets for Shadow replay benchmarking:

```bash
# 1. Migrate data from a MaiBot / A_Memorix directory into FishHarness (pass --no-copy-emojis to skip stickers)
fish-harness migrate-maibot --maibot-dir /path/to/maibot --config config.toml
# Or point directly to database & memory directories:
# fish-harness migrate-maibot --db-path /path/to/MaiBot.db --memorix-dir /path/to/A_Memorix --config config.toml

# 2. Export a multi-scenario replay dataset from MaiBot.db (--redact anonymizes nicknames & group cards)
fish-harness replay export --db-path /path/to/MaiBot.db --output replay.json --per-category 6 --redact

# 3. Run offline replay (--mode mock for zero-cost smoke tests, or --mode live for real model evaluation)
fish-harness replay run --dataset replay.json --config config.toml --mode mock
```

### Evaluating Group Participation

Use the five synthetic scenarios to check situations where another member already answered, follow-up questions directed at the bot, `@`-mentions of someone else, quotes of the bot, and bot-to-bot chatter. The command below neither connects to QQ nor calls external models:

```bash
fish-harness replay run --dataset examples/group-participation.json --config config.example.toml --mode mock --output scorecard.json
```

Annotate scenarios with `expect_reply: true` or `expect_silent_or_passive: true` (unannotated scenarios are excluded from scoring). Inspect `participation_counts` and per-scenario `participation` entries. Intentional silence, Pre-Gate skips, and indeterminate outcomes (empty output, intercepted drafts, errors, etc.) are counted separately. This metric evaluates only whether the bot chose to speak—not answer quality—and does not affect the exit code for hard constraint checks.

The built-in mock responds deterministically to human messages, so two `unexpected_reply` cases are expected in mock mode. Evaluating a real model requires configuring API keys and switching to `--mode live`, which consumes model quota. Static replay does not simulate arrival timing; asynchronous preemption and yielding tests live in `tests/test_group_participation.py`.

To test reply targets, run `fish-harness replay run --dataset examples/social-targets.json --config config.example.toml --mode mock`. Label an expected reply with `expect_quote_msg_id` or `expect_reply_to_user_id` and inspect `target_counts`. Only explicit quotes or @-mentions count as evidence. A missing target is reported separately. Set dataset-level `isolate_scenarios: true` to rebuild the temporary database and agent per scenario, including any seed imports. The default keeps a continuous session. Replay and diagnostics count deliberate silence in `silent_turns` and empty or blocked completions in `unresolved_turns`.

Common CLI subcommands:
- `fish-harness init [--output config.toml] [--force]` — Generate a fully commented initial configuration file
- `fish-harness run [--config config.toml] [--live|--shadow] [--no-onebot] [--no-sleep-time] [--host 127.0.0.1] [--port 18002] [--log-level INFO] [--log-file PATH]` — Launch FishHarness runtime and Web GUI
- `fish-harness check-update [--config config.toml] [--json]` — Query GitHub Releases for latest version, release notes, and upgrade commands (pull-only, zero telemetry)
- `fish-harness diagnose [--config config.toml] [--hours 24] [--session SESSION] [--json] [--output PATH] [--llm-review] [--export-regressions PATH] [--no-redact]` — Generate multi-dimensional diagnostics at zero LLM cost, with optional redacted LLM architecture review and failure-to-regression mining
- `fish-harness migrate-maibot [--maibot-dir DIR | --db-path DB | --memorix-dir DIR] [--config config.toml] [--no-copy-emojis]` — Import legacy MaiBot SQLite memories and stickers
- `fish-harness replay export|run ...` — Export and execute multi-scenario regression benchmarks

---

## Non-Intrusive Update Checks & Release Watch

FishHarness includes a **100% non-intrusive, pull-based, zero-telemetry** GitHub Releases update checker so you can stay up to date on releases and security fixes:

- **Never sends QQ / OneBot DMs or group alerts**: Update notices appear only in the local Web GUI top banner (with one-click copyable upgrade commands and per-version dismiss), `fish-harness check-update` CLI output, and a single startup log line.
- **Zero telemetry and zero tracking**: Sends only `User-Agent: FishHarness/<version>`, `Accept: application/vnd.github+json`, and `If-None-Match` (ETag caching—`304 Not Modified` responses do not count against rate limits) to `https://api.github.com/repos/bianwuqiong/fish-harness/releases/latest`. Never transmits QQ numbers, install IDs, or private data, and fails silently in offline or firewalled environments without blocking startup or chat.
- **CLI Check & Upgrade Commands**:
  ```bash
  # Manually check for the latest release (supports --json)
  fish-harness check-update --config config.toml

  # Upgrade to a stable release tag (recommended):
  git fetch --tags && git checkout <tag> && pip install -e .

  # Upgrade Git development branch (main):
  git pull && pip install -e .

  # Upgrade Docker Compose deployment:
  git pull && docker compose up -d --build
  ```
- **Opt-Out of Background Update Checks**: Set `update_check_enabled = false` under `[engine]` in `config.toml` to disable periodic background checks completely (manual checks via `fish-harness check-update` or Web GUI **System → Version & Updates** remain available):
  ```toml
  [engine]
  update_check_enabled = false        # Disable automatic background update checks
  update_check_interval_hours = 12.0  # Poll interval in hours (with ETag caching)
  update_check_repo = "bianwuqiong/fish-harness"
  ```
- **Official Release Channels & Subscriptions**: Download official release packages (`.whl`, `.tar.gz`, and `SHA256SUMS.txt`) from [GitHub Releases](https://github.com/bianwuqiong/fish-harness/releases), browse release notes and discussions in [GitHub Discussions Announcements](https://github.com/bianwuqiong/fish-harness/discussions/categories/announcements), and click **Watch → Custom → Releases** at the top right of the repository for native GitHub release notifications.

---

## Scheduled Tasks & Proactive Reminders

FishHarness includes a **single-brain, SQLite-persistent, fail-closed** scheduled tasks and reminders subsystem so your bot can proactively send natural, persona-consistent reminders at the requested time—and deterministically `@`-mention target users in group chats:

- **Persistent & Multi-Schedule**: Stored in the SQLite `scheduled_tasks` table (survives restarts) with support for one-shot (`once`), daily (`daily`), weekly on specified weekdays (`weekly`), and fixed-interval (`interval`) schedules using either absolute timestamps or relative delays.
- **4 Static Frozen Tools (Zero KV-Cache Regression)**: `schedule_task_create`, `schedule_task_list`, `schedule_task_update`, and `schedule_task_cancel` are registered statically in the frozen `ToolRegistry`. `<turn_context>` includes local time and weekday so expressions like "tomorrow morning" or "next Monday" resolve accurately.
- **Event-Driven `SchedulerDaemon`**: Wakes immediately on task create/update/cancel, uses atomic DB claims to prevent double-firing, recovers stuck `firing` tasks on startup, and honors `misfire_grace_seconds`.
- **Single-Brain Wake-Up + Guaranteed Group `@`-Mentions + Fallback**: Triggers wake the primary LLM via `<scheduled_task_trigger>` through the session actor queue. For group reminders, the host layer guarantees the first deliverable bubble includes all valid target `at_user_ids` (strictly blocking peer bots and skipping auto-forward collapse so `@` pings are never swallowed). If the LLM errors or times out, a deterministic text fallback (`⏰ 定时提醒：...`) is delivered automatically so critical reminders are never silently dropped.
- **Sandbox Dry-Run Isolation**: Tasks created in Sandbox or Dry-Run mode are automatically stamped `dry_run_only = true` and are never dispatched to real QQ by the background daemon, while remaining safely testable via **Dry-Run Trigger** in **System → Scheduled Tasks**. The preview uses an isolated temporary session with only text reply and silence actions. It may use model quota. It leaves the task, fire count and live history untouched. Pending and firing tasks can both be cancelled. Cancellation stops subsequent bubbles but cannot retract a request already sent to the gateway. A reminder needs a successful receipt to count as delivered.
- **Fail-Closed ACLs & Multi-User Group Safety**: Independent scope switches are enforced at tool execution, Web GUI APIs, and pre-delivery checks. **In group chats, non-owner members can only update or cancel tasks they created and can only `@`-mention themselves (third-party `@` mentions are rejected)**; the verified owner can manage all tasks in the group and target any valid non-bot human.

```toml
[scheduler]
enabled = true
timezone_offset_hours = 8.0
allow_owner_private = true   # Default: owner private chat only
allow_owner_group = false    # Opt-in: allow owner to schedule reminders in groups
allow_human_private = false  # Opt-in: allow non-owner humans in private chat
allow_human_group = false    # Opt-in: allow group members (own tasks & self-@ only)
allowed_user_ids = []        # Optional allowlist of QQ IDs (empty = all allowed by scope flags)
```

---

## Data-Driven Continuous Improvement (Telemetry + Diagnostics + Regression Loop)

FishHarness ships an **unobtrusive dual-layer telemetry → automated diagnostics → failure-to-regression mining** flywheel so 24/7 social agents can continuously improve from real production traffic without manually grepping massive logs:

1. **Dual-Layer Structured Telemetry**:
   - Alongside full `turn_traces` and `session_events`, FishHarness writes bounded lifecycle events to a `telemetry_events` SQLite table (`telemetry_enabled = true`, `telemetry_retention_days = 30`, `telemetry_max_rows = 200000` by default; telemetry write errors never block foreground turns).
   - Covers 7 lifecycle stages: `ingress.decoded` (media decoding / image tiling overlap / ASR), `gate.decision` (Pre-Gate wake / buffer / rate limit / debounce / preemption skip), `turn.waterfall` (8-stage latency breakdown + KV-Cache cliff attribution), `tool.outcome` (parallelism / error codes / duration), `delivery.outcome` (bubbles vs. merged forward cards & fallbacks), `quality.signal` (automated anomaly detection & conservative implicit user-correction signals), and `sleep.consolidation` (background memory & profile health).
2. **`fish-harness diagnose` Zero-LLM Diagnostics CLI**:
   - Performs 100% offline SQL/Python analysis over recent windows (with automatic backward compatibility for Day-1 `turn_traces`), producing a 0–100 health score, 8-stage p50/p95 latency waterfall, gate funnel, cold/warm KV-Cache hit rates & cliff causes, tool reliability stats, and `P0`/`P1`/`P2` prioritized engineering recommendations. Pass `--llm-review` optionally to request deeper architectural commentary on the **anonymized summary only** (no raw chats or secrets sent):
   ```bash
   # Generate a Markdown diagnostics report for the past 24 hours (zero LLM cost by default)
   fish-harness diagnose --config config.toml --hours 24

   # Export JSON report and automatically mine anomalies into a redacted regression dataset
   fish-harness diagnose --config config.toml --hours 24 --json --output report.json --export-regressions regressions.json

   # Optional redacted LLM architecture review over the summary metrics
   fish-harness diagnose --config config.toml --hours 24 --llm-review
   ```
3. **Failure-to-Regression Miner**:
   - Scans tool failures, KV-Cache cliffs, intercepted plain-text drafts, delivery failures, and implicit user corrections, exporting a `ReplayDataset` JSON directly compatible with `fish-harness replay run`.
   - **Mandatory PII Redaction by Default (`redact=True`)**: Deterministically replaces QQ numbers, group IDs, nicknames, and session keys with pseudonyms (`owner_1`, `user_1`, `group_1`, `peer_bot_1`) and masks API keys, Bearer tokens, emails, phone numbers, and local file paths. Review free text for identifying details before sharing.
   - Mined cases run in isolation. `metadata.trigger_source` reports the exact message IDs, a matching trace summary or, only if both are absent, a preceding batch within 15 seconds. Missing and withdrawn triggers are counted in `mined_summary.skipped_missing_trigger` and `skipped_recalled_trigger`. Ordinary continuous replay is unchanged.
   ```bash
   fish-harness replay run --dataset regressions.json --config config.toml --mode mock
   ```
4. **Web GUI "Insights" Tab**:
   - The 7th tab in the local console (backed by read-only redacted endpoints `/api/diagnostics/report`, `/api/diagnostics/events`, and `/api/diagnostics/export-regressions`) visualizes health score, CSS latency waterfalls, Pre-Gate funnel, KV-Cache cliff reasons, and tool tables across `6h / 24h / 72h / 7d` and per-session filters. Clicking any cliff or anomaly `trace_id` jumps straight to its turn in **Traces**, with one-click Markdown report copy and redacted `.json` regression download.

---

## Architecture Inspirations

FishHarness draws direct engineering inspiration from leading modern agent harness designs:

- **OpenAI Codex Harness**: `SQ`/`EQ` asynchronous session actor queues, turn interruption and live Steering preemption, and static frozen tool prefixes.
- **DeepSeek Harness**: Token-0 byte-locked prefixes optimized for Disk KV-Cache, full `reasoning_content` preservation across multi-turn tool calls, and tiered reasoning effort (`low` / `high` / `none`).
- **Letta (MemGPT) Sleep-Time Compute**: Offloading expensive bi-temporal fact extraction, Episode archiving, persona profile refreshes, and context compaction into idle background windows for `0%` foreground latency overhead.

---

## Support the Project

FishHarness is and will always remain free and source-available. If it has helped you, you may [voluntarily support continued maintenance via Alipay, WeChat Pay, or PayPal](./SUPPORT.md). Sponsorship does not affect software functionality, licensing, or issue handling.

---

## License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`), an MIT-style permissive **source-available** license for everyone except Anthropic, PBC (not OSI-approved open source). See [LICENSE](./LICENSE) and [NOTICE](./NOTICE) for details.

Copyright (c) 2026 bianwuqiong.
