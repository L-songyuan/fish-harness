# Contributing to FishHarness / 贡献指南

感谢你关注并参与 **FishHarness** 的开发与完善！无论是提交 Bug 报告、完善文档、新增 LLM/搜索/媒体适配，还是优化核心引擎与 Web GUI，我们都非常欢迎。

---

## 开发环境搭建 / Development Setup

要求 **Python 3.12+**。

```bash
git clone https://github.com/bianwuqiong/fish-harness.git
cd fish-harness

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pytest -v
```

启动本地开发模式（无需真实 QQ / NapCat 连接，内置 6-Tab Web GUI 与交互沙盒）：

```bash
fish-harness init --output config.toml
fish-harness run --config config.toml --shadow --no-onebot --port 18002
```

访问 `http://127.0.0.1:18002` 即可在 **Sandbox** 中调试单脑循环、工具调用、思维链与记忆检索。

---

## 核心架构约束 / Architectural Invariants

提交改动前，请务必了解并遵守 FishHarness 的核心设计不变量（由 `tests/test_contracts_c1_c10.py` 守护）：

1. **KV-Cache 前缀稳定性（Token-0 Frozen Prefix）**
   - System Prompt 与 `ToolRegistry` 工具 Schema 在会话期间必须保持字节级冻结；禁止将时间戳、随机采样示例、动态人设拼接注入到 System Prompt 中。
   - 实时时间、说话人画像、别名命中等动态信息统一放进最新 `user` 消息的 `<turn_context>`，并随 `SessionEvent` 持久化冻结。
   - 多轮工具调用内保留 `reasoning_content` 原样回放，跨轮历史保持 append-only。
2. **确定性零 LLM Pre-Gate 与防互聊隔离**
   - 群聊同群其他机器人（`peer_bot`）消息严格走被动缓存（`passive_buffer`），绝不触发 LLM 唤醒或引用回复，防止机器人循环互聊。
   - 禁止在 Pre-Gate 中重新引入额外的“Planner / 意图分类”小模型调用。
3. **单一真相日志（Append-Only `SessionEvent`）**
   - 媒体二进制数据通过 `media_cache` 落盘外部化，避免原始 base64 膨胀 SQLite `session_events`。
   - 长工具输出走 `ToolResultStore` 自动落盘截断并支持按需分页读取。
4. **默认安全与防泄漏（Fail-Closed & Secret Scrubbing）**
   - 默认以 `--shadow` 模式启动（绝不向外部 QQ 发消息），仅在显式开启 `--live` 且 OneBot `get_login_info` 身份校验通过后才放行出站。
   - 所有 `/api/config`、`/api/status`、Trace、SSE 推送与日志均必须经过密钥脱敏。
   - 所有外部 URL 抓取（`web_fetch`、图片下载等）必须经过 SSRF 校验（禁止访问 loopback / 内网 / 链路本地地址）。

---

## 提交 Pull Request 前的检查清单 / PR Checklist

- [ ] **全部单元测试与契约测试通过**：运行 `pytest -v` 零失败，并为你新增或修复的行为补充对应测试。
- [ ] **零隐私与零密钥**：确保代码、测试夹具和文档中不包含真实 QQ 号、群号、个人昵称、API Key、Token 或本机绝对路径（请统一使用 `100001`、`200001`、`300001` 等合成占位 ID）。
- [ ] **配置与文档同步**：如果新增或变更了 `HarnessConfig` 字段、环境变量或 CLI 参数，请同步更新 `config.example.toml`、`.env.example`、`README.md` 与 `README_EN.md`。
- [ ] **许可证合规**：所有提交的代码须为你原创或兼容 [MITNC-1.0](./LICENSE) 的实现。向本仓库提交的 Contribution 默认按 [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)（`LicenseRef-MITNC-1.0`，面向除 Anthropic, PBC 以外所有人的源码可用许可证）授权。

---

## 提交 Issue 建议 / Reporting Issues

提交 Bug 报告时，请尽量附带：
- Python 版本与操作系统
- 复现步骤（尽量能在 `--shadow --no-onebot` 沙盒或单元测试中最小化复现）
- 脱敏后的 `TurnTrace` JSON（可在 Web GUI **Traces** 页面复制，已自动脱敏）或错误堆栈
