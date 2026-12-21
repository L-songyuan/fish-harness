# FishHarness

[![Release](https://img.shields.io/github/v/release/bianwuqiong/fish-harness)](https://github.com/bianwuqiong/fish-harness/releases)
[![CI](https://github.com/bianwuqiong/fish-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/bianwuqiong/fish-harness/actions/workflows/ci.yml)
[![Discussions](https://img.shields.io/github/discussions/bianwuqiong/fish-harness)](https://github.com/bianwuqiong/fish-harness/discussions)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![Protocol](https://img.shields.io/badge/Protocol-OneBot_v11-00A8E8.svg)](https://github.com/botuniverse/onebot-11)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1_Native-6366F1.svg)](https://api-docs.deepseek.com/)

**简体中文** | [English](./README_EN.md)

**DeepSeek-V4.1 原生单脑社交 Agent Harness（OneBot v11 / QQ）——告别 `Planner → Replyer` 裂脑流水线，面向现代推理与多模态大模型的极简高缓存社交智能体运行时。**

> **English**: Single-brain social agent runtime for **OneBot v11 / QQ** built natively for modern reasoning, multimodal, and tool-calling models (DeepSeek-V4.1 & OpenAI-compatible APIs), with an 85–92% KV-Cache hit rate, zero-LLM Pre-Gate, 7-tab local Web GUI, and continuous telemetry diagnostics. Read the full documentation in **[README_EN.md](./README_EN.md)**.

---

## 为什么做 FishHarness？

传统 QQ / 社交 Bot 框架大多诞生于“小模型弱推理 + 外部硬编排”时代，每条消息往往要穿过冗长的裂脑流水线（`Planner → 意图路由 → 记忆改写 → VLM 转述图片 → Replyer → 风格重写 → 后台摘要`）。在 DeepSeek-V4.1 等新一代原生推理、原生视觉、原生并行工具调用大模型普及之后，这种旧架构反而成了最大瓶颈：

1. **Token 与 KV-Cache 灾难性浪费（85%+ 冗余开销）**：每回合拆成 6~12 次互不共享前缀的 LLM 调用，且在 System Prompt 中动态拼接时间、随机示例和人设补丁，直接击穿服务端 Disk KV-Cache。
2. **思维链与多模态能力被“阉割”**：多轮工具调用之间丢失 `reasoning_content`，图片/动图被压成单句转述文本，原生视觉与推理模型沦为“盲人传话筒”。
3. **群聊并发与社交边界脆弱**：消息连发时产生重复回复、上下文错位，甚至出现同群多个机器人互相 `@` 的无限死循环。
4. **可观测性黑盒**：出问题时只能翻滚动日志，难以一眼看清每轮的 KV 命中率、思维链、并行工具耗时与送达回执。

**FishHarness 的答案很直接**：把编排复杂度留在确定性的 Harness 宿主层，把真正的思考、看图、检索与表达交给**单一冻结前缀的现代大模型**。

---

## 系统架构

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

### 群聊里有人接话时

普通群聊中，鱼在查资料时可能已有群友回答。若有可能相关的新真人消息已通过 Pre-Gate 排队，鱼会在下一次推理前或执行单纯的发言动作前让出本轮（Traces 显示 `superseded`）。下一轮能看到原问题、已完成的只读查询结果和新消息，自行决定补充、纠正或沉默。未执行的草稿不会进入聊天历史，本轮退还自主发言额度。

连续最多让出一次。直接提问（@、引用鱼、叫名字）、私聊、已经执行写操作的轮次保持原流程。仅作背景的消息不会触发重判，也不能作为本轮置顶记忆或绘图的授权依据。已开始发送的消息不会因此撤回。

### 接住上一句话

明确引用另一条消息或 @ 其他人的独立话题会排队，含糊的插话仍交给主模型判断。配置单字别名“鱼”时，“鱼，你怎么看”可以叫到它，“今晚吃烤鱼”按普通闲聊处理。短回应的气泡间隔通常更短，仍在原有时间范围内。

鱼主动提问并成功发出后，被问者在原有冷却期内可直接接话一次。同一批次的连续补充一起处理。真实 @ 和引用仍按原规则唤醒，群聊暂停、机器人隔离、频控和权限检查始终有效。模型可在 `emit_reply` 上用 `await_reply_to` 指向本轮真人消息 ID。末条是简短问句且对象唯一时，宿主也能识别。

### 撤回、接话与暂缓插话

- **撤回**　收到 [OneBot v11 撤回通知](https://github.com/botuniverse/onebot-11/blob/master/event/notice.md) 后，按会话、原作者和消息 ID 处理。撤回本身不会唤醒鱼。等待中的原话和引用预览会被移除，受影响的推理或剩余气泡会停止。尚未提交时，同批其他群友的消息会保留。若已完成只读查询，仍有效的问题可基于更新后的历史重新判断一次。已执行的写操作、已提交到网关的消息及独立创建的提醒无法借此撤销。
- **历史范围**　以追加的撤回标记过滤后续活跃历史、线索、新的记忆整理及诊断回放。新版压缩摘要附带来源 ID，涉及撤回时整段不再注入。原始日志、已有的 Trace、已生成的长期记忆、缓存文件及外部模型已经收到的数据不会被追溯删除。旧版摘要缺少来源 ID，仍可能进入上下文。撤回不等于从所有位置擦除，也无法识别别人另行复制的文字。
- **等对方说完**　群友明确希望鱼先别插话时，模型可以选择 `stay_silent(give_space_to_msg_id=原消息ID)`。在 Live 群聊中，该成员接下来的普通发言最多五分钟仅作背景。主动点名、@、引用鱼或撤回请求可提前恢复。该状态只在当前进程生效，其他成员、发送权限和提醒计划不变。
- **避免重复**　网关只在成功分发后登记有效消息 ID。默认十分钟内同一会话、同一作者的重投会被忽略，窗口至少覆盖过期阈值，进程内最多保留 4096 条。重启或淘汰后不保证普通消息去重。真实送达的本机消息会进入会话引用缓存，群名片渲染出的 @ 名称不会被当成手打呼语。
- **流式与工具边界**　兼容端应提供有效 `finish_reason` 或 `[DONE]`。无结束标记的断流、损坏的事件或截断的工具批次会报错。独立只读工具仍可并行。首个成功终结动作之后的串行调用只记录 `skipped_after_terminal`，不会执行。

### 共同经历和记忆范围

- 后台记忆和历史压缩从输入消息与送达回执整理对话。失败、预览、未发草稿及推理不计作发言。旧回执仅能使用已发送的预览。超长历史按完整轮次分批处理，单轮超出上限会明确标注省略。
- 在 `[engine]` 将 `conversation_cues_enabled` 设为 `false` 可关闭以下两种线索，默认开启。鱼主动沉默时可用 `revisit_msg_id` 标记本群某人的一条短近况。30 分钟至 7 天内，此人再发普通消息、单独 @ 鱼或单独引用鱼时可获得一次待确认的背景提示。鱼在 `emit_reply` 填写 `remember_keyword` 后，只有成功送达的短气泡中确实出现的原词才能索引原话。30 天内群里再提这个词时可回看，例如“北极站”。
- 自动巡检对每个会话的记忆整理、历史压缩分别退避。失败阶段在 60 秒后重试，连续失败时等待时间加倍，最长一小时。失败的整理不会推进进度或拦住压缩。手动触发可立即重试，重启会重置退避时间。
- 仅读取本会话最近 64 条对话线索备注，每轮最多提示两条。线索随事件保存，时限仅控制再次提示，不删除历史。线索不会自行唤醒、设置提醒或授权工具。请在 Traces 查看该轮使用的线索条数。
- **旧库升级**　启动时自动新增会话画像表、管理视图和索引，原有数据保留。模型读取画像、别名、记忆和分页工具结果时限定当前群或私聊，旧 `scope=all` 也按当前会话执行。无会话来源的旧画像及人工覆盖仅供管理端查看。旧版以纯数字群号保存的别名，仅在该人已有对应群画像时启用。显式全局置顶可跨会话只读检索，不允许从普通会话撤回。已有会话历史和摘要不会回溯重写。升级前建议备份数据目录。

## 实测对比

以下指标基于真实多人群聊 + 私聊连续运行样本脱敏对比（旧版裂脑多阶段管线 vs. FishHarness 单脑架构）：

| 维度 | 传统裂脑管线（Legacy Pipeline） | FishHarness 单脑架构 | 提升 / 变化 |
| --- | --- | --- | --- |
| **每回合平均 LLM 调用次数** | `8.56` 次 / turn | **`1.14` 次 / turn** | **降低 86.7%** |
| **热会话 KV-Cache 命中率** | `< 15%`（每阶段重置 Prompt） | **`85% – 92%`**（Token-0 冻结前缀 + Append-Only） | **显著降低推理延迟与费用** |
| **多轮推理连续性** | 工具调用后丢失思维链 | **完整回放 `reasoning_content`** | 复杂多步任务一致性大幅提升 |
| **多模态与长图/动图理解** | 额外 VLM 转述一跳（丢细节）或整图压扁 | **原生视觉 + `<=8` 帧 MSE 动图故事板 + 长图自动重叠切片 & 无损原图 `crop_zoom`** | 直接看清 GIF/WebP/APNG 动作与超长截图小字，支持跨轮次局部无损放大 |
| **只读工具并发** | 串行逐个执行 | **`asyncio.gather` 并行派发**（写操作串行隔离） | 多查询/查记忆+看表情包单轮并行完成 |
| **同群机器人防互聊** | 依赖 Prompt 软约束 | **确定性 0-LLM Pre-Gate + 宿主出站过滤** | `0` LLM 消耗、彻底杜绝循环互聊 |
| **长回答与代码/表格防刷屏** | 多条长文本或散乱表格刷屏 | **自动合并转发卡片**（长回复、代码块及 Markdown 表格自动折叠并完整保留格式、支持主动 `as_forward`、失败自动降级普通气泡） | 技术解答/代码/表格折叠为单条精致卡片，不打断群聊 |
| **长期记忆沉淀开销** | 前台阻塞抽取 | **`Sleep-Time` 空闲窗口后台整理** | **前台对话 `0%` 额外延迟** |

---

## 5 分钟快速开始

### 环境要求
- **Python 3.12+**
- 任意 **OneBot v11** 协议端（推荐 [NapCatQQ](https://github.com/NapNeko/NapCatQQ) 开启正向 WebSocket）——若仅体验 Web GUI 与沙盒，可暂不安装 OneBot 协议端！
- 一个 DeepSeek API Key 或任意 OpenAI 兼容推理/多模态接口

### 1. 安装 FishHarness

#### 方式 A（推荐稳定版 — 从 GitHub Releases 安装）

直接前往 [GitHub Releases](https://github.com/bianwuqiong/fish-harness/releases) 下载最新稳定版的 `.whl` 安装包（页面附带 `SHA256SUMS.txt` 校验文件）：

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install fish_harness-*.whl
```

或者通过 Git 检出对应稳定版 Tag（例如 `v0.4.1`）：

```bash
git clone --branch v0.4.1 https://github.com/bianwuqiong/fish-harness.git
cd fish-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e .

# 后续升级到新稳定版 Tag：
git fetch --tags && git checkout <tag> && pip install -e .
```

#### 方式 B（跟踪最新开发版 `main`）

如果你希望体验 `main` 分支的最新改动或参与贡献开发：

```bash
git clone https://github.com/bianwuqiong/fish-harness.git
cd fish-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e .

# 后续拉取 main 最新提交升级：
git pull && pip install -e .
```

### 2. 初始化配置与密钥

```bash
fish-harness init --output config.toml
cp .env.example .env
```

编辑 `.env`，填入你的主聊天模型密钥与 OneBot Token：

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
ONEBOT_ACCESS_TOKEN=your-onebot-access-token
```

编辑 `config.toml`，修改 `[bot]` 与 `[onebot]` 核心项：

```toml
[bot]
bot_qq = "100001"               # 机器人 QQ 号（启动后强制与 OneBot get_login_info 校验一致）
owner_qq = "200001"             # 主人 QQ 号
nickname = "FishBot"
allowed_group_ids = ["300001"]  # 允许服务的群号白名单

[onebot]
ws_url = "ws://127.0.0.1:3001"  # NapCat 正向 WebSocket 地址
outbound_enabled = false        # 默认 Shadow 模式，绝不误发消息
```

**升级提示**　群聊默认只发送显式回复工具生成的消息。没有工具调用时，模型的普通正文可能夹带草稿。可在 `[engine]` 设置 `plain_text_fallback`。

| 值 | 允许纯文本兜底的场景 |
| --- | --- |
| `"private"`（默认） | 仅私聊，旧配置未指定时也采用此值 |
| `"off"` | 所有会话都要求显式回复工具 |
| `"all"` | 群聊和私聊，适用于依赖纯文本的模型。无标记的草稿也可能被发送 |

开启兜底时，含内部上下文或思考标签的正文、明确被截断或过滤的正文都会整条拦截。Traces 中的 `stay_silent_fallback_blocked` 会显示原因，不会重试，并计入群聊自主发言频控额度以防不调用工具的模型反复空转。建议先在 Sandbox 检查模型能否调用 `emit_reply`。

### 3. 配置 NapCat OneBot v11（正向 WebSocket）

在 NapCat WebUI 的网络配置中新增一条 **WebSocket 服务器（Forward WS）**：
- 监听地址：`127.0.0.1`、端口：`3001`
- Token：与 `.env` 中的 `ONEBOT_ACCESS_TOKEN` 保持一致
- 开启心跳（推荐 `30000ms`）

### 4. 以 Shadow 模式启动并打开本地 Web GUI

```bash
# 连接 OneBot 但禁止任何外发（推荐首次使用）
fish-harness run --config config.toml --shadow

# 或者完全不连 OneBot，纯本地体验 Web GUI 与沙盒
fish-harness run --config config.toml --shadow --no-onebot
```

浏览器打开 **`http://127.0.0.1:18002`**，在 **Sandbox** 标签页测试对话、看图、工具调用与思维链，在 **Traces** 标签页检查 KV-Cache 命中率与气泡预览。

### 5. 验证无误后切换 Live 模式

确认 Web GUI 顶部显示 OneBot 已连接且 `login_verified` 校验通过后，可直接：
- 在命令行以 `--live` 启动：`fish-harness run --config config.toml --live`
- 或在 Web GUI 侧边栏点击 **Shadow / Live** 切换开关（带二次确认保护）

切换到 Live 后，已经在 Shadow 下开始推理的回合仍只生成预览。

### Docker 部署（可选）

```bash
cp config.example.toml config.toml
cp .env.example .env
# 编辑 config.toml（如需连接宿主机 NapCat，将 ws_url 设为 ws://host.docker.internal:3001）
docker compose up -d --build

# 后续拉取新代码并重建镜像升级：
git pull && docker compose up -d --build
```

容器默认以安全 `--shadow` 模式启动，仅将 Web GUI 绑定在宿主机 `127.0.0.1:18002`，数据持久化挂载在 `./data`（`docker-compose.yml` 采用本地 `build: .` 构建，升级时需通过 `git pull && docker compose up -d --build` 重新构建镜像）。

---

## 内置 7-Tab Web GUI 与交互式沙盒

**可选配置编辑器（默认关闭）** 在启动服务的进程环境中设置 `FISH_GUI_EDIT_TOKEN`（至少 32 个字符，建议用 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 单独生成，勿使用模型密钥）。仅在回环地址监听且加载了实际 TOML 文件时开放。请通过本机或 SSH 隧道访问，勿公开代理。仅在项目 .env 中填写不会自动导出此变量。

进入「系统与配置 → 聊天模型与人格」，输入管理令牌并读取文件。可修改主聊天模型、Base URL、密钥和人格。人格上限从 320 提至 8192 字符，旧版补丁标记仍会被清理，若清理会改变文本，编辑器将拒绝保存。升级前请检查已有长人格。密钥留空保留原配置，更换地址需同时指定新密钥并使用 HTTPS。新密钥以明文写入 TOML，优先于环境变量，勿提交配置文件。保存需要目录可写及可替换文件，单文件只读挂载不支持。保存后需重启服务。运行时快照在重启前保持原值。

**可选重启按钮** 仅适用于使用 systemd 托管的 run 命令。确认服务设置了 `Restart=on-failure` 或 `Restart=always` 且退出码 75 会触发重启，再在进程环境设置 `FISH_GUI_RESTART=systemd`。未配置自动拉起时请勿启用，否则进程退出后将保持离线。保存后重新输入令牌并确认重启。程序会校验配置、关闭服务并以 75 退出，页面检测到新实例后刷新。正在处理的消息可能中断。

FishHarness 自带零外部前端构建依赖的深色实时控制台（默认监听 `http://127.0.0.1:18002`，所有配置接口和日志自动脱敏，绝不回传原始密钥）：

| 标签页 | 核心功能 |
| --- | --- |
| **Dashboard** | 实时在线状态、OneBot 连接与账号一致性锁、并发槽位与 `429` 冷却遥测、待触发定时任务数角标、KV-Cache 命中率 / TTFT / 每轮 LLM 调用均值趋势图、Shadow/Live 一键切换 |
| **Traces** | 基于 **SSE (`/api/traces/stream`)** 实时推送每轮 `TurnTrace`，可展开查看完整 `reasoning_content` 思维链、并行工具入参与耗时、气泡预览与送达回执 |
| **Memory** | 管理三层记忆：L1 精准置顶规则（`pinned_facts` 增删改）、L2/L3 混合检索记忆条目（FTS5 + NumPy Cosine）、人物画像与别名、Episode 摘要及手动触发 Sleep-Time |
| **Emojis** | 表情包画廊预览，支持内容指纹去重、一键注册/取消注册/禁用表情 |
| **Sandbox** | **强制 Dry-Run 演练沙盒（永远不向真实 QQ 发消息）**：自由切换私聊/群聊、模拟主人/群友/同群其他机器人身份、引用消息、上传图片验证多模态与工具链 |
| **Insights（改进洞察）** | **零 LLM 成本自动化诊断面板**：健康总评（0–100 / A–D 分级）、8 阶段耗时瀑布图（p50/p95）、Pre-Gate 门控漏斗、KV-Cache 断崖归因（点击 `trace_id` 直达 Traces）、工具健康与并行度、P0/P1/P2 优化建议与一键导出脱敏回归集（`.json`） |
| **System** | 版本与更新卡片（支持一键检查更新）、定时任务管理与沙盒试触发（Dry-Run）卡片、脱敏配置视图（`/api/config`）、OneBot 心跳与重连诊断、Sleep-Time 守护进程状态及手动触发按钮 |

---

## 模型与搜索后端兼容表

### LLM & 多模态后端

| 能力模块 | 配置段 | 兼容服务 | 说明 |
| --- | --- | --- | --- |
| **主聊天 / 视觉 / 推理** | `[chat]` | **DeepSeek 官方 API** (`api.deepseek.com/v1`)、各类 OpenAI 兼容中转、SiliconFlow、自建 **vLLM / SGLang** | 支持自定义 `effort_map`、`send_reasoning_effort`、按需客户端并发调度 `max_concurrency`（默认不限）及 `no_proxy_hosts` |
| **向量检索（可选）** | `[embedding]` | OpenAI `/embeddings`、SiliconFlow（如 Qwen3-Embedding / BGE）、vLLM / Ollama 兼容端点 | 默认关闭，未配置 Key 时**自动无痛降级为纯 SQLite FTS5**；开启后启用 FTS5 + 内存 NumPy Float32 混合检索（`<5ms`） |
| **语音识别 ASR（可选）** | `[asr]` | OpenAI `/audio/transcriptions` 及兼容端点（Whisper / SenseVoice / FunAudio 等） | 自动将 QQ 语音条转写为文本并注入上下文 |
| **语音合成 TTS（可选）** | `[tts]` | OpenAI `/audio/speech`（`provider = "openai"`）或 MiMo TTS（`provider = "mimo"`） | 驱动 `send_voice` 终端动作发送语音消息 |
| **图像生成（可选）** | `[image_gen]` | 任意 OpenAI 兼容 `/images/generations` 端点 | 同时支持 `b64_json` 与经 SSRF 校验的 `url` 返回 |

### 并发限制按需配置

不同模型服务的限流机制差异很大，因此 FishHarness 默认**不启用客户端并发上限**（`max_concurrency = 0` 或省略），仅在你需要保护严格并发槽位配额时按需开启：

| 服务类型 | 推荐配置 | 行为说明 |
| --- | --- | --- |
| **DeepSeek 官方 API / OpenRouter / 自建 vLLM & SGLang** | 保持默认 `max_concurrency = 0`（或省略） | 不在客户端人为排队阻塞，最大化并发吞吐；如遇偶发 `HTTP 429` 仍会自动触发抖动退避重试（`2–5s` jitter backoff） |
| **限并发中转 / 固定并发槽套餐 / 团队共享 Key** | 显式设置 `max_concurrency = N`（例如 `3`） | 启用**同源同 Key 共享并发池**（Chat / Embedding / 生图若指向相同 `origin + api_key` 自动合并计数）、**前台优先 / 后台自动让路**调度及 `429` 释放槽位退避 |

```toml
[chat]
# 默认不限并发（适合官方 API / OpenRouter / 自建推理服务）：
max_concurrency = 0
shadow_max_concurrency = 0

# 若使用严格限并发中转/套餐（例如单账号 3 路并发），改为正整数即可：
# max_concurrency = 3
# shadow_max_concurrency = 1  # 0/省略时在 max_concurrency > 0 下自动回落为 1 槽，避免与旧实例争抢配额
```

### 联网搜索与网页抓取（`[web_search]`）

内置基于 `httpx` 的 **SSRF 安全抓取器**（DNS 解析后锁定公网 IP、拒绝回环/内网/链路本地地址、按域名 `max_per_host` 限流），并支持 7 种搜索后端、`SearchBackendError` 结构化错误码与 `300s` 冷却熔断自动切换（`provider = "auto"` 默认按 `tavily → exa → searxng → edge（启用时） → yahoo → so360 → duckduckgo` 顺次择优；显式设置 `provider` 时将其置顶并保留自动兜底）：

| Provider | 所需配置 | 特点 |
| --- | --- | --- |
| **`tavily`** | `TAVILY_API_KEY` | 专为 Agent 设计的结构化搜索摘要 |
| **`exa`** | `EXA_API_KEY`（可选） | 有 Key 走 Exa API，未配置 Key 时自动回退零配置 Exa MCP |
| **`searxng`** | `SEARXNG_URL` | 自建聚合元搜索，隐私可控、无第三方配额限制 |
| **`edge`** | `browser_enabled = true`（可选开启） | **零额外依赖隔离本地 Edge/Chrome CDP 桥接**：驱动 Bing 搜索与动态 JS 页面渲染，默认关闭以兼容无头容器 |
| **`yahoo`** | 无需任何 Key | 免密钥 Yahoo Search HTML 兜底（自动解包真实公开链接） |
| **`so360`** | 无需任何 Key | 免密钥 360 搜索（`so.com`）HTML 兜底（中文检索友好） |
| **`duckduckgo`** | 无需任何 Key | 免密钥 DuckDuckGo HTML 兜底 |

- **冷却熔断与可观测错误**：任一后端触发 `HTTP 429` 或反爬挑战时记录结构化 `SearchBackendError` 并进入冷却（默认 `300s`），后续 `auto` 调用自动跳过冷却中引擎；全部失败时透传逐引擎错误码便于排查。
- **隔离本地浏览器桥接（可选 `LocalBrowserBridge`）**：`browser_enabled` 默认 `false`。桌面环境开启后复用本机 Microsoft Edge / Chrome 与现有 `httpx`/`websockets`（无需 Playwright 或浏览器扩展），使用 `<data_dir>/browser-search-profile` 独立 Profile（绝不读取个人历史与 Cookie）、临时标签页（`browser_max_tabs = 2`）、空闲自动退出（`browser_idle_shutdown_s = 180.0`）；同时支持 `web_fetch(render_js=true)` 与 JS 占位页自动渲染兜底，并由 CDP `Fetch.requestPaused` 强制执行 SSRF 公网校验与单页子资源上限（`64`）。

```toml
[web_search]
enabled = true
provider = "edge"               # 默认 "auto"；桌面端启用隔离浏览器后可优先走 "edge"
browser_enabled = true          # 默认 false（无头 Server / Docker 环境保持关闭即可）
# browser_executable = ""       # 留空自动探测本机 Edge / Chrome
browser_idle_shutdown_s = 180.0 # 空闲 180s 自动释放浏览器进程
browser_max_tabs = 2
# proxy = "http://127.0.0.1:7890"
```

---

## 可选：从旧版 MaiBot 迁移与离线回放 CLI

如果你此前运行过旧版 MaiBot，可使用内置命令行工具将已有记忆、人物画像、别名与表情包无损导入 FishHarness 的 SQLite 库，并导出脱敏样本进行 Shadow 回放评测：

```bash
# 1. 从指定 MaiBot / A_Memorix 目录迁移数据到 FishHarness（支持 --no-copy-emojis 跳过表情包）
fish-harness migrate-maibot --maibot-dir /path/to/maibot --config config.toml
# 也可显式指定数据库与记忆目录：
# fish-harness migrate-maibot --db-path /path/to/MaiBot.db --memorix-dir /path/to/A_Memorix --config config.toml

# 2. 从 MaiBot.db 导出多场景回放数据集（--redact 自动脱敏昵称与群名片）
fish-harness replay export --db-path /path/to/MaiBot.db --output replay.json --per-category 6 --redact

# 3. 执行离线回放（支持 --mode mock 零消耗冒烟 或 --mode live 真实模型评测）
fish-harness replay run --dataset replay.json --config config.toml --mode mock
```

### 评估该不该接话

用五个合成场景检查群友已经答完、直接追问、@其他人、引用鱼和机器人互聊。下面的命令不连接 QQ，也不调用外部模型。

```bash
fish-harness replay run --dataset examples/group-participation.json --config config.example.toml --mode mock --output scorecard.json
```

在场景上设 `expect_reply: true` 或 `expect_silent_or_passive: true`，未标注的场景不计分。查看 `participation_counts` 和逐条 `participation`。主动沉默、门控跳过和无法判断（空输出、拦截、报错等）分别计数。该指标只评价是否接话，不评价内容正确性，也不影响硬性约束检查的退出码。

内置 mock 固定回复真人，预期会出现两次 `unexpected_reply`。评估实际模型需配置密钥并切换到 `--mode live`，会消耗模型额度。静态回放不模拟消息到达时序，异步接话场景见 `tests/test_group_participation.py`。

要评估回复对象，运行 `fish-harness replay run --dataset examples/social-targets.json --config config.example.toml --mode mock`。给应回复的场景加 `expect_quote_msg_id` 或 `expect_reply_to_user_id`，查看 `target_counts`。只认气泡中的明确引用或 @，缺少证据单独列出。设置数据集顶层 `isolate_scenarios: true` 可逐场景重建临时库和引擎，导入种子时也会逐场景执行。默认连续回放。回放和诊断中 `silent_turns` 只统计主动沉默，空输出和拦截计入 `unresolved_turns`。

常用 CLI 子命令一览：
- `fish-harness init [--output config.toml] [--force]` — 生成带完整注释的初始配置文件
- `fish-harness run [--config config.toml] [--live|--shadow] [--no-onebot] [--no-sleep-time] [--host 127.0.0.1] [--port 18002] [--log-level INFO] [--log-file PATH]` — 启动 FishHarness 主服务与 Web GUI
- `fish-harness check-update [--config config.toml] [--json]` — 主动查询 GitHub Releases 最新版本、更新日志与升级命令（纯拉取、零遥测）
- `fish-harness diagnose [--config config.toml] [--hours 24] [--session SESSION] [--json] [--output PATH] [--llm-review] [--export-regressions PATH] [--no-redact]` — 零 LLM 成本生成多维诊断报告，支持可选脱敏 LLM 评审与异常回归集挖掘
- `fish-harness migrate-maibot [--maibot-dir DIR | --db-path DB | --memorix-dir DIR] [--config config.toml] [--no-copy-emojis]` — 导入旧版 MaiBot SQLite 记忆与表情包
- `fish-harness replay export|run ...` — 导出并运行多场景回归评测

---

## 版本更新检查与发布订阅

FishHarness 内置**100% 零打扰、纯拉取（Pull-Based）、零遥测**的 GitHub Releases 更新检查机制，方便你及时获知新版本与安全修复：

- **绝不向 QQ / OneBot 发送任何私聊或群提醒**：更新提示仅出现在本地 Web GUI 顶部横幅（可一键复制升级命令或按版本号忽略）、`fish-harness check-update` 命令行与启动日志单行提示中。
- **零遥测与零用户追踪**：仅向 `https://api.github.com/repos/bianwuqiong/fish-harness/releases/latest` 发送 `User-Agent: FishHarness/<version>`、`Accept: application/vnd.github+json` 与 `If-None-Match`（ETag 缓存，`304 Not Modified` 不消耗 API 配额），绝不上报 QQ 号、安装 ID 或任何隐私信息；离线/防火墙环境下静默跳过，永不阻塞启动或聊天。
- **命令行检查与升级**：
  ```bash
  # 手动检查最新版本（支持 --json 输出）
  fish-harness check-update --config config.toml

  # 稳定版 Tag 升级（推荐）：
  git fetch --tags && git checkout <tag> && pip install -e .

  # Git 开发版（main）升级：
  git pull && pip install -e .

  # Docker Compose 部署升级：
  git pull && docker compose up -d --build
  ```
- **如何关闭自动更新检查（Opt-Out）**：在 `config.toml` 的 `[engine]` 段将 `update_check_enabled` 设为 `false` 即可完全关闭后台周期检查（仍可随时手动运行 `fish-harness check-update` 或在 Web GUI「系统与配置 → 版本与更新」中手动检查）：
  ```toml
  [engine]
  update_check_enabled = false        # 设为 false 关闭后台自动检查
  update_check_interval_hours = 12.0  # 默认每 12 小时拉取一次（带 ETag 缓存）
  update_check_repo = "bianwuqiong/fish-harness"
  ```
- **官方发布通道与订阅推荐**：你可以在 [GitHub Releases](https://github.com/bianwuqiong/fish-harness/releases) 下载包含 `.whl` / `.tar.gz` 与 `SHA256SUMS.txt` 的正式发布包，在 [Discussions 公告区](https://github.com/bianwuqiong/fish-harness/discussions/categories/announcements) 浏览版本公告与讨论，并点击本仓库右上角 **Watch → Custom → Releases** 接收 GitHub 原生新版本通知。

---

## 定时任务与主动提醒

FishHarness 内置**单脑原生、SQLite 持久化、默认拒绝（Fail-Closed）**的定时任务与主动提醒系统，让机器人能在指定时间以自然人设主动发出提醒，并支持群聊必 `@` 目标账号：

- **持久化与多周期支持**：任务存储在 SQLite `scheduled_tasks` 表中（重启不丢失），支持单次（`once`）、每日（`daily`）、每周指定星期（`weekly`）与固定间隔（`interval`），支持绝对时间或相对延迟。
- **4 个静态冻结工具（KV-Cache 零回退）**：`schedule_task_create`、`schedule_task_list`、`schedule_task_update`、`schedule_task_cancel` 静态注册在冻结的 `ToolRegistry` 中；`<turn_context>` 自动附带本地时间与中文星期，帮助模型准确解析“明天早上”“下周一”等口语表达。
- **事件驱动守护协程 `SchedulerDaemon`**：创建/修改/取消立即唤醒，原子事务抢占防重触发，启动自动恢复异常 `firing` 状态，支持漏触发宽限期（`misfire_grace_seconds`）。
- **单脑主动唤醒 + 群聊强制 `@` + 失败兜底**：到点后经 `<scheduled_task_trigger>` 串行唤醒主模型生成贴合人设与上下文的提醒；群聊任务由宿主层强制确保首条气泡携带目标 `at_user_ids`（严禁 `@` 同群其他机器人，且默认不折叠为转发卡片以免吞掉 `@` 提醒）；若到点时模型异常超时，自动发送确定性文本兜底（`⏰ 定时提醒：...`）。
- **沙盒安全隔离**：Sandbox 或 Dry-Run 会话创建的任务自动标记 `dry_run_only = true`，后台守护进程绝不会自动将其发送到真实 QQ，但可在 Web GUI「系统与配置 → 定时任务」中安全执行**沙盒试触发（Dry-Run）**。试触发使用隔离的临时会话，仅允许文本回复和沉默，仍可能消耗模型额度。预览不认领任务、不推进触发次数、不写正式历史。待触发和执行中的任务都可取消。取消后会停止后续气泡，已提交给网关的消息无法撤回。没有成功回执时不再记为送达。
- **严格权限控制与多人防滥用**：支持按角色与会话维度独立开关，并在工具执行、Web GUI 接口与到期投递三处强制校验。**群聊中普通成员仅可管理自己创建的任务，且只能 `@` 自己（禁止代 `@` 主人或其他群成员）**；群内经校验的主人可管理本群全部任务并指定任意合法真人 `@` 目标。

```toml
[scheduler]
enabled = true
timezone_offset_hours = 8.0
allow_owner_private = true   # 默认仅开放主人私聊
allow_owner_group = false    # 按需开启：允许主人在群聊创建定时提醒
allow_human_private = false  # 按需开启：允许其他真人私聊创建提醒
allow_human_group = false    # 按需开启：允许群内普通成员创建提醒（仅限管理自己任务、仅可@自己）
allowed_user_ids = []        # 非空时仅允许白名单内的 QQ 号使用
```

---

## 数据驱动持续改进（埋点 + 诊断 + 回归闭环）

FishHarness 内置**零侵入双层埋点 → 自动化诊断 → 失败用例自动挖掘回归**的数据飞轮，让 24/7 运行的社交智能体能够基于真实线上数据持续迭代，无需人工翻查海量滚动日志：

1. **双层结构化埋点（Dual-Layer Telemetry）**：
   - 在保留原有 `turn_traces` / `session_events` 历史轨迹的同时，新增有界留存的 `telemetry_events` SQLite 表（默认 `telemetry_enabled = true`、`telemetry_retention_days = 30`、`telemetry_max_rows = 200000`，写入异常永不阻塞前台对话）。
   - 覆盖 7 大生命周期阶段：`ingress.decoded`（媒体解码/切图重叠度/ASR）、`gate.decision`（Pre-Gate 唤醒/缓冲/限流/防抖/跳过抢占）、`turn.waterfall`（8 阶段耗时拆分 + KV-Cache 断崖归因字段）、`tool.outcome`（并行度/错误码/耗时）、`delivery.outcome`（普通气泡 vs 合并转发及回退）、`quality.signal`（自动异常检测与保守的隐式用户纠正识别）与 `sleep.consolidation`（后台巩固与画像健康）。
2. **`fish-harness diagnose` 零成本诊断 CLI**：
   - 基于 SQL/Python 即可 100% 离线分析最近窗口（且对 Day-1 历史 `turn_traces` 自动向后兼容），输出 0–100 健康总评、8 阶段 p50/p95 延迟瀑布、门控漏斗、KV-Cache 冷/热命中率与断崖归因、工具可靠性及按 `P0`/`P1`/`P2` 排序的工程优化建议；如需深度架构点评，可按需加上 `--llm-review`（仅发送脱敏摘要，不传原始隐私或密钥）：
   ```bash
   # 生成过去 24 小时的 Markdown 诊断报告（默认零 LLM 消耗）
   fish-harness diagnose --config config.toml --hours 24

   # 输出 JSON 报告并自动挖掘近 7 天异常为脱敏回归测试集
   fish-harness diagnose --config config.toml --hours 24 --json --output report.json --export-regressions regressions.json

   # 按需调用后台模型对脱敏摘要给出架构改进建议
   fish-harness diagnose --config config.toml --hours 24 --llm-review
   ```
3. **异常到回归集自动挖掘（Failure-to-Regression Miner）**：
   - 自动扫描工具报错、KV-Cache 断崖、纯文本草稿拦截、投递失败、隐式用户纠正等异常轮次，导出直接兼容 `fish-harness replay run` 的 `ReplayDataset` JSON。
   - **默认强制 PII 脱敏（`redact=True`）**：确定性化名替换 QQ 号、群号、昵称与会话键（`owner_1`、`user_1`、`group_1`、`peer_bot_1`），并自动掩码 API Key、Bearer Token、邮箱、手机号与本地文件路径，分享前仍需检查自由文本中的个人信息。
   - 挖掘结果默认逐场景隔离，避免同群样本互相影响。按消息 ID、匹配的 Trace 摘要、仅在两者均缺失时才用此前 15 秒内的批次定位，来源见 `metadata.trigger_source`。缺失和已撤回的触发样本分别计入 `mined_summary.skipped_missing_trigger` 和 `skipped_recalled_trigger`。普通连续回放保持原行为。
   ```bash
   fish-harness replay run --dataset regressions.json --config config.toml --mode mock
   ```
4. **Web GUI「改进洞察 (Insights)」标签页**：
   - 控制台新增第 7 个标签页「改进洞察」（背后由脱敏只读接口 `/api/diagnostics/report`、`/api/diagnostics/events` 与 `/api/diagnostics/export-regressions` 驱动），支持按 `6h / 24h / 72h / 7d` 与会话筛选可视化查看健康总评、纯 CSS 阶段耗时瀑布图、门控漏斗、KV-Cache 断崖归因与工具表格；点击任意断崖或异常的 `trace_id` 即可直接跳转并定位到「实时对话与思维链」，同时支持一键复制 Markdown 报告与下载脱敏 `.json` 回归集。

---

## 设计灵感与致谢

FishHarness 的核心架构深受以下前沿 Agent Harness 工程实践启发：

- **OpenAI Codex Harness**：`SQ`/`EQ` 异步会话 Actor 队列、消息打断与 Steering 抢占、静态工具前缀冻结。
- **DeepSeek Harness**：面向 Disk KV-Cache 的 Token-0 字节级前缀锁定、多轮工具调用中的原生 `reasoning_content` 保留回放、分层推理力度（`low` / `high` / `none`）。
- **Letta (MemGPT) Sleep-Time Compute**：将耗时的双时间轴事实抽取、对话 Episode 归档、人物画像刷新与长上下文压缩迁移至空闲窗口后台执行，实现前台对话 `0%` 延迟开销。

---

## 支持项目

本项目始终免费、源码可用（Source-Available）。如果它帮助到了你，可以通过[支付宝、微信支付或 PayPal 自愿赞助后续维护](./SUPPORT.md)。赞助不影响软件功能、授权或问题处理。

---

## 许可证

本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`），这是一款面向除 Anthropic, PBC 以外所有人的 MIT 风格宽松**源码可用（Source-Available）**许可证（非 OSI 认证的开源协议），详见 [LICENSE](./LICENSE) 与 [NOTICE](./NOTICE)。

Copyright (c) 2026 bianwuqiong.
