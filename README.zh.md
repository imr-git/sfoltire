[English](README.md) | [Español](README.es.md) | **中文**

# sfoltire

[![CI](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml/badge.svg)](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/jonidimo/sfoltire)](https://github.com/jonidimo/sfoltire/releases) [![许可证](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![rustls, zero OpenSSL](https://img.shields.io/badge/Rust-rustls%20%C2%B7%20zero--OpenSSL-orange?logo=rust) [![Benchmark Dossier](https://img.shields.io/badge/Benchmark%20Dossier-interactive-blue)](https://jonidimo.github.io/sfoltire/)

基于 Rust + PostgreSQL 17（`pgvector`）构建的本地、兼容 OpenAI 的 **上下文网关（Context Gateway）**、**四路混合 RAG** 与 **双时态真相账本**。在单张消费级 GPU（如 RTX 3090 24 GB）上，当 KV 缓存上限（`106K–131K` tokens）本会触发 `HTTP 400 context_length_exceeded` 时，仍能让长时间自主编码与多模态智能体会话持续运行。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ui-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/ui-light.png">
    <img alt="sfoltire 网页界面" src="docs/assets/ui-light.png" width="900">
  </picture>
</p>

## 核心基准结果

在 RTX 3090（24 GB）上使用 Qwen4-35B-A3B（TabbyAPI EXL3，131K 上下文）与 Qwen3.8-27B（llama.cpp，106K 上下文）实测。数据直接取自基准报告。

<p align="center"><img src="docs/assets/benchmarks-hero.svg" alt="B5 overflow 8/8 vs 0/8, B2 peak 29.8K vs 98.9K, B7 4/4 vs 0/4" width="900"></p>

| 套件 | Direct | Headroom | **sfoltire** |
| --- | --- | --- | --- |
| **B5** 真实溢出（185K 原始 > 131K） | `0/8`（HTTP 400） | `0/8`（HTTP 400） | **`8/8`**（峰值 41.4K） |
| **B2** 峰值上下文（~65K Python 代码） | `98.9K` | `97.8K` | **`29.8K`**（-69.8%） |
| **B1** 总 Token（确定性代码 + fuzz + JSON，Qwen4） | 总和 `59.1K–66.5K`（峰值 `23.3K–26.5K`，`8/8`） | 总和 `39.3K–49.3K`（`-25.9%` 至 `-33.5%`，峰值 `14.9K–19.0K`，`xhigh` 下 **`0/8` 失败**） | **总和 `4.0K–8.0K`**（`-87.7%` 至 `-93.8%`，峰值 `1.4K–3.6K`，low/xhigh 及 Qwen4 off 均 `8/8`） |
| **B4** 真实智能体（Pi 1.10.0，`n=1`） | `9/9` | — | **`9/9`**（8/8 unittest + `EP-8841`） |
| **B6** 混合检索 | FTS `R@1 0.20` | — | **`R@1 0.20 → 0.76` / MRR `0.813`** |
| **B7** 过期上下文矛盾 | `0/4` | `0/4` | **`4/4`** |

### 👉 [**打开交互式基准报告**](https://jonidimo.github.io/sfoltire/) — 三语、深色/浅色、无外部 CDN

## 架构

```mermaid
flowchart LR
  A["Coding Agent<br/>(Pi / OpenCode / Hermes)"] --> G["sfoltire Gateway<br/>:8083"]
  subgraph S["sfoltire"]
    direction TB
    G --> R["Prefix-Safe ReFold"]
    G --> T["Epistemic Truth Ledger"]
    G --> H["4-Leg Hybrid Search<br/>PostgreSQL 17 + pgvector"]
    G --> M["Media Normalizer"]
  end
  R --> L["Local LLM<br/>(TabbyAPI / llama.cpp / LM Studio / Ollama)"]
  T --> L
  H --> L
  M --> L
```

## 60 秒快速开始（Windows / macOS / Linux，基于 Docker）

```bash
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
cp .env.example .env   # set SFOLTIRE_UPSTREAM to your local LLM
docker compose up -d
```

**PowerShell（Windows）**

```powershell
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
Copy-Item .env.example .env
docker compose up -d
```

然后打开 `http://localhost:8083`（网页界面），并将你的编码智能体（`pi`、`opencode`、Hermes 等）指向 `http://localhost:8083/v1`。首次启动会下载约 2.3 GB 的 `bge-m3` 权重（缓存在 Docker 卷中）。

> [!IMPORTANT]
> **Windows + Docker Desktop 主机连通性。** 要让 `host.docker.internal` 访问本地 LLM，请在 LM Studio 中启用 **"Serve on Local Network"**，或使用 `--host 0.0.0.0` 运行 `llama-server` / TabbyAPI，并在 Windows 防火墙中允许其访问**专用网络**。
>
> **笔记本性能有限？** 可在另一台机器上运行 LLM：`SFOLTIRE_UPSTREAM=http://<局域网-LLM-IP>:8080/v1`。

**原生二进制：** 在 [GitHub Releases](https://github.com/jonidimo/sfoltire/releases) 提供 `.exe`（Windows）、Linux 与 macOS 压缩包。先用 `docker compose up -d postgres embedder` 启动 Postgres 与嵌入服务，再执行 `sfoltire migrate && sfoltire serve`。

```text
 Cline · Roo Code · OpenCode · Pi · MinAgent · Cherry Studio · Open WebUI
        └──► sfoltire :8083  (context gateway · RAG · ReFold · blackboard)
                └──► Ollama · LM Studio · llama.cpp · TabbyAPI (:8080 / :1234 / :11434)
        将每个客户端的 OpenAI base URL 指向 http://127.0.0.1:8083/v1
```

> **OpenCode + Ollama：** 保持 OpenCode 原生 `ollama` provider 不变，另外添加一个 `sfoltire` provider，并将其 `baseURL` 设为 `http://127.0.0.1:8083/v1`；覆盖 `ollama` 自身的 `baseURL` 会破坏 `/api/tags` 发现（`UnsupportedPackageError`）。已有会话需运行一次 `/models` 以选择新 provider。
>
> **Ollama 对长对话返回 HTTP 400：** 其 OpenAI 接口无论模型窗口多大都默认使用 4096 tokens，因此请使用 `OLLAMA_CONTEXT_LENGTH=32768`（或你的实际窗口大小）启动 `ollama serve`；sfoltire 会从 `/api/ps` 读取实时值。

## 与生态方案的对比

| 层级 | 示例 | 工作方式 | 关系 |
| --- | --- | --- | --- |
| CLI 输出过滤 | `RTK` | 在命令输出到达智能体之前进行过滤 | 互补 |
| MCP 插件 | `Context Mode`、`LeanCTX` | 智能体侧工具/钩子，需智能体主动接入 | 不同层 |
| 透明 HTTP 网关 | `Headroom` | 无需插件的 OpenAI 兼容代理 | 同一层 |
| 透明 HTTP 网关 | **`sfoltire`** | 同样的代理模式，针对单卡 24 GB 本地 GPU 优化：水位线以下保留 KV 前缀、本地多媒体修复、PostgreSQL 17 认知黑板 | — |

## 坦诚的局限与 v0.2 路线图

- **Top-K 而非全局计数：** 混合检索返回最相关的片段；穷举式计数/聚合（SQL / map-reduce 工具）计划在 v0.2 提供。
- **防循环事件账本**，用于检测并打断智能体循环。
- **外部基准：** `LongMemEval`、`NoLiMa`、`RULER`。
- **可选的音频折叠。**
- 需要 PostgreSQL 17 + `pgvector` 以及兼容 OpenAI 的嵌入端点。`B4` 结果仅为单次运行（`n=1`）。

## 架构分层

1. **传输与约束解码：** 逐字节 HTTP/SSE 透传；保留 `response_format`、`tools` 与 GBNF 语法。
2. **有状态 ReFold 与记忆：** 超过水位线时按错误优先折叠，4K 图像归一化与短视频关键帧，四路 RRF + Personalized PageRank 召回。
3. **应用层模式校验：** Pydantic / Zod / Serde 位于你的应用中，代理不会注入 4xx 拒绝。
4. **执行与认知真相：** 单元测试、`tree-sitter` 诊断，以及双时态账本（`VERIFIED_TRUE` / `FALSIFIED` / `CLAIMED` / `STALE`）。

## 流式韧性

`SFOLTIRE_STREAM_IDLE_TIMEOUT_SECS`（默认 `120`，`0` 为禁用）是每个 SSE 分块的空闲看门狗：上游停顿时，流会以合成的 `finish_reason: "length"` 与 `[DONE]` 正常结束，绝不会是 `stop`。`SFOLTIRE_LOOP_MAX_REASONING_CHARS`（默认 `32000`，`0` 为无限制）在启用 `loop_break` 时限制失控的思维链；在 Ollama/LM Studio 单端口场景下改用纯 Rust 词法检测器，避免与生成争用。

## MCP 服务器（8 个工具）

`sfoltire mcp`（stdio）：`recall_memory`、`search_hybrid`、`list_projects`、`upsert_project`、`truth_query`、`report_fact`、`blackboard_stats`、`code_inspect`。

## 测试

```bash
cargo fmt --all -- --check
cargo test --workspace -- --test-threads=8
```

## 更多信息

完整技术参考（API、MCP、环境变量、详细基准表）见 [README.md](README.md)（英文）以及三语的[交互式报告](https://jonidimo.github.io/sfoltire/)。
