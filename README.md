# JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING

[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![Crate](https://img.shields.io/badge/Crate-jepa--hydra--router-blue.svg)](Cargo.toml)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-green.svg)](Cargo.toml)

Standalone Rust crate (`jepa-hydra-router`) extracted from `US-QFEX-Alpha-Momentum-Trader` for **JEPA-guided multi-provider LLM auto-routing**, **circuit-breaker failover**, and **4-stage quantitative multi-agent analysis** across **Local Obliterated MLX/OpenAI gateways**, **Apple Intelligence (`apple-ai-bridge`)**, **NVIDIA NIM**, **Google Gemini**, and **Antigravity (`antigravity-bridge`)**.

---

## Requirements

Rust `1.85` or newer (edition `2024`), `cargo`, and outbound HTTPS access for remote providers (NVIDIA NIM, Gemini, Yahoo Finance RSS). Local inference (`LocalObliterated`, `AppleAi`, `AgyDelegation`) runs entirely offline on `127.0.0.1`. On macOS, `NVIDIA_API_KEY` can also be resolved from Keychain via `/usr/bin/security`.

## Key Features

- **Self-Supervised 8-D JEPA (`src/jepa.rs`)**: Latent market-state predictor encoding OHLCV log returns, candle geometry, volume ratio, and 10-bar DCT-II frequency rhythm, with elastic identity regularization ($0.5 \cdot I$), VICReg-style variance floor, incremental `jepa_weights.json` persistence, and strictly causal $O(N)$ backtest masking.
- **Hydra Auto-Router (`src/hydra.rs`)**: JEPA-regime-aware routing and circuit-breaker failover across 5 providers:
  1. `LocalObliterated` — Local OpenAI-compatible MLX / Ollama / LM Studio / `llama.cpp` (`http://127.0.0.1:8080/v1`)
  2. `AppleAi` — `apple-ai-bridge` (`http://127.0.0.1:8080/v1`, model `apple-ai`)
  3. `NvidiaNim` — NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) with JEPA-tiered Nemotron 3.5 models (`bolt-e4b` / `lightning-30b-a3b` / `super-vl-120b-a12b`)
  4. `Gemini` — Google Gemini OpenAI-compatible endpoint (`/v1beta/openai/chat/completions`, `gemini-2.5-flash`)
  5. `AgyDelegation` — `antigravity-bridge` multi-agent delegation (`http://127.0.0.1:8787/agy`)
- **4-Stage Quantitative Agent Pipeline (`src/trading_agents.rs`)**: `Technical Analyst` -> `Bull & Bear Researchers` -> `Risk Manager` -> `Portfolio Manager`, with Yahoo Finance RSS headline injection, `enable_thinking: false`, `max_tokens: 256`, ticker-isolated `agent_memory.json`, bounded AI parameter seeding (`ai_opti_seeds.json`), and non-blocking stealth distillation (`local_reasoning_adapter.jsonl`).
- **Simulation-to-Live Parity**: `run_native_agents_with_hydra` connects `HydraRouter` directly into the 4-stage pipeline, while `evaluate_jepa_causal_mask` guarantees zero future-bar lookahead during backtesting.

## Quick start

```sh
git clone https://github.com/PahtrikProper/JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING.git
cd JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING
cp .env.example .env
cargo test
cargo run --example jepa_and_hydra_routing
```

## Safety and limitations

Review `.env`, `hydra_config.example.json`, and provider API limits before enabling remote inference. Never commit `.env`, `jepa_weights.json`, `agent_memory.json`, or `local_reasoning_adapter.jsonl` (all ignored in `.gitignore`). Quantitative forecasts, agent decisions, and AI parameter seeds are experimental research tools and **not financial advice**.

---

> **Benchmark:** Structured after institutional event-driven systems (clean separation of **Domain Primitives**, **Self-Supervised World Model**, **Routing/Circuit-Breaker Control Plane**, **Multi-Agent Pipeline**, and **Persistence**), documenting every data contract, mathematical formula, state transition, environment variable, and public function in `jepa-hydra-router`.

---

## Table of Contents
1. [System Architecture & Concurrency Model](#1-system-architecture--concurrency-model)
2. [Domain Types & Data Contracts](#2-domain-types--data-contracts)
3. [Self-Supervised 8-D JEPA (`src/jepa.rs`)](#3-self-supervised-8-d-jepa-srcjepars)
4. [Hydra Auto-Router & Circuit Breaker (`src/hydra.rs`)](#4-hydra-auto-router--circuit-breaker-srchydrars)
5. [4-Stage Multi-Agent Pipeline & Stealth Distillation (`src/trading_agents.rs`)](#5-4-stage-multi-agent-pipeline--stealth-distillation-srctrading_agentsrs)
6. [Replication Guide (Step-by-Step Setup)](#6-replication-guide-step-by-step-setup)
7. [Environment Variables & JSON Configuration Reference](#7-environment-variables--json-configuration-reference)
8. [Persisted State & Runtime Artifacts](#8-persisted-state--runtime-artifacts)
9. [Operational Runbook, Diagnostics & Verification](#9-operational-runbook-diagnostics--verification)
10. [Function-by-Function Annotated Reference](#10-function-by-function-annotated-reference)

---

## 1. System Architecture & Concurrency Model

### 1.1 Module Topology
```text
src/lib.rs              (Bar, EntryMode, ExitMode, StrategyParams, symbol helpers, Keychain reader)
 ├── src/jepa.rs        (8-D latent encoder, DCT-II rhythm, online W predictor, VICReg guard, causal mask)
 ├── src/hydra.rs       (ProviderKind, HydraConfig, HydraRouter, JEPA regime escalation, circuit breaker)
 └── src/trading_agents.rs (AgentLlmConfig, Yahoo RSS, 4-stage pipeline, AI opti seeds, stealth observer)
```

### 1.2 Execution Flow & Thread Isolation
```text
OHLCV Bars ─▶ [ 8-D JEPA (`src/jepa.rs`) ]
                  │  direction, predicted_return_score,
                  │  regime_surprise, surprise_p90, confidence
                  ▼
         [ HydraRouter (`src/hydra.rs`) ]
          ├─ Low surprise & prefer_local=true:
          │    LocalObliterated (1) ─▶ AppleAi (2) ─▶ NvidiaNim (3) ─▶ Gemini (4) ─▶ AgyDelegation (5)
          └─ High surprise (>=0.65 or >=p90) or confidence >=0.70 or HYDRA_PREFER_LOCAL=false:
               NvidiaNim (tiered) ─▶ Gemini ─▶ AgyDelegation ─▶ AppleAi ─▶ LocalObliterated
                  │
                  ▼  (circuit breaker: max_consecutive_failures=2 -> 120s cooldown)
         [ 4-Stage Pipeline (`src/trading_agents.rs`) ]
          1. Technical Analyst
          2. Bull Researcher + Bear Researcher
          3. Risk Manager (1.0x leverage, SL/TP/trailing)
          4. Portfolio Manager (BUY / SELL / HOLD + 2-sentence rationale)
                  │
                  ├─▶ agent_memory.json (ticker-normalized, max 50 entries)
                  ├─▶ strategies/<SYMBOL_SLUG>/ai_opti_seeds.json (bounded StrategyParams)
                  └─▶ Stealth Observer (detached bg thread, E-core QoS) ─▶ local_reasoning_adapter.jsonl
```

Background helpers (`trigger_ai_param_seeds_if_stale`, `trigger_background_agent_if_stale`, and the stealth distillation observer) use `OnceLock<Mutex<HashSet<String>>>` deduplication guards and spawn detached `std::thread` workers so callers never block on remote LLM latency.

---

## 2. Domain Types & Data Contracts

### 2.1 Core Primitives (`src/lib.rs`)
- `Bar`: `{ ts: i64, open: f64, high: f64, low: f64, close: f64, volume: f64 }`.
- `EntryMode`: `Breakout | Pullback` (`#[serde(rename_all = "snake_case")]`).
- `ExitMode`: `TrailingAtr | FixedTarget | DonchianOpposite`.
- `StrategyParams`: `{ lookback: usize, entry_mode: EntryMode, exit_mode: ExitMode, stop_atr_mult: f64, target_atr_mult: f64, trailing_atr_mult: f64 }`.

### 2.2 JEPA & Hydra Contracts (`src/jepa.rs`, `src/hydra.rs`)
- `JepaForecast`: `{ direction: &'static str, predicted_return_score: f64, regime_surprise: f64, surprise_p90: f64, confidence: f64 }`.
- `ProviderKind`: `LocalObliterated | AppleAi | NvidiaNim | Gemini | AgyDelegation`.
- `ProviderEndpoint`: `{ kind: ProviderKind, enabled: bool, base_url: String, model: String, max_tokens: u32, enable_thinking: bool, priority: u8 }`.
- `HydraConfig`: `{ endpoints: Vec<ProviderEndpoint>, nvidia_fast_model: String, nvidia_balanced_model: String, nvidia_hard_model: String, circuit_breaker_cooldown_secs: u64, max_consecutive_failures: u32, prefer_local_on_low_surprise: bool }`.
- `HydraResponse`: `{ provider: ProviderKind, model: String, content: String }`.

### 2.3 Multi-Agent Contracts (`src/trading_agents.rs`)
- `AgentLlmConfig`: `{ base_url: String, api_key: Option<String>, model: String, timeout_secs: u64 }`.
- `AgentMemoryEntry`: `{ ticker: String, timestamp: String, decision: String }`.
- `AgentReport`: `{ ticker: String, technical: String, bull_case: String, bear_case: String, risk_review: String, decision: String }`.
- `AgentStance`: `Buy | Sell | Hold`.

---

## 3. Self-Supervised 8-D JEPA (`src/jepa.rs`)

### 3.1 Latent State Encoding
Each bar $t$ is encoded relative to `prev_close` and causal average volume $\bar{V}$ into an 8-dimensional latent vector $z_t \in [-1, 1]^8$:

| Dim | Feature | Formula |
|---|---|---|
| `0` | Log return | $\tanh(\ln(C_t / C_{t-1}))$ |
| `1` | Normalized range | $\tanh((H_t - L_t) / C_{t-1})$ |
| `2` | Candle body | $\tanh((C_t - O_t) / C_{t-1})$ |
| `3` | Upper wick | $\tanh((H_t - \max(O_t, C_t)) / C_{t-1})$ |
| `4` | Lower wick | $\tanh((\min(O_t, C_t) - L_t) / C_{t-1})$ |
| `5` | Volume ratio | $\text{clamp}(V_t / \bar{V}, 0, 5)/5 - 0.2$ |
| `6` | DCT-II low-freq trend | $\tanh(\text{DCT}_1(r_{t-9..t}))$ |
| `7` | DCT-II high-freq chop | $\tanh(\text{DCT}_2(r_{t-9..t}))$ |

### 3.2 Online Predictor, Elastic Anchor & VICReg Guard
- **Transition Matrix:** Learns $z_{t+1} \approx W z_t$ where $W \in \mathbb{R}^{8 \times 8}$ starts at $0.5 \cdot I$, updates with learning rate $\eta = 0.05$, L2 decay $\lambda = 10^{-4}$, and an **elastic anchor toward $0.5 \cdot I$** (`5e-4 * (anchor - W[i][j])`) to prevent rank-1 collapse.
- **VICReg-Style Collapse Guard:** Tracks variance of $\hat{z}_{t+1,0}$ across steps; if $\text{Var} < 10^{-8}$, outputs `"NEUTRAL"` with `confidence = 0.05`.
- **Direction & Confidence:** Thresholds at $\pm 0.0005$ (`"BULLISH"` / `"BEARISH"` / `"NEUTRAL"`). `regime_surprise` is normalized L2 prediction error; `surprise_p90` is the 90th percentile of observed errors.
- **Causal Backtest Parity (`evaluate_jepa_causal_mask`):** Computes an $O(N)$ strictly causal per-bar allow mask (`true` unless JEPA predicts `"BEARISH"` with `predicted_return_score < -0.002`), using only prefix volume and bars $\le t$.

---

## 4. Hydra Auto-Router & Circuit Breaker (`src/hydra.rs`)

### 4.1 Routing & Regime Escalation
- **High-Conviction / High-Surprise Check (`is_high_conviction_regime`):**
  Returns `true` when `confidence >= 0.70 || regime_surprise >= 0.65 || (surprise_p90 > 0.0 && regime_surprise >= surprise_p90)`.
- **Low-Surprise + `prefer_local_on_low_surprise = true`:**
  Orders healthy enabled endpoints by ascending `priority` (`LocalObliterated(1)` -> `AppleAi(2)` -> `NvidiaNim(3)` -> `Gemini(4)` -> `AgyDelegation(5)`).
- **High-Surprise or `prefer_local_on_low_surprise = false`:**
  Escalates remote/frontier providers first (`NvidiaNim` -> `Gemini` -> `AgyDelegation` -> `AppleAi` -> `LocalObliterated`).

### 4.2 NVIDIA NIM Model Tiering (`select_nvidia_model`)
- **Fast** (`nvidia/nemotron-3.5-bolt-e4b`): `regime_surprise < 0.25 && confidence < 0.50`
- **Hard** (`nvidia/nemotron-3.5-super-vl-120b-a12b`): `regime_surprise >= 0.65` or `(surprise_p90 > 0.0 && regime_surprise >= surprise_p90)`
- **Balanced** (`nvidia/nemotron-3.5-lightning-30b-a3b`): all other regimes (or when `jepa` is `None`)

### 4.3 Circuit Breaker & Wire Protocol
- **Failure Tracking:** `record_failure` increments `consecutive_failures`; once `>= max_consecutive_failures` (default `2`), sets `tripped_until = now + Duration::from_secs(circuit_breaker_cooldown_secs)` (default `120s`).
- **Recovery:** `record_success` resets `consecutive_failures = 0` and clears `tripped_until`.
- **Wire Normalization:** `LocalObliterated`, `AppleAi`, `NvidiaNim`, and `AgyDelegation` normalize to `/chat/completions` (injecting `chat_template_kwargs: { enable_thinking }` for `LocalObliterated` and `NvidiaNim`). `Gemini` normalizes to `/openai/chat/completions` and reads `choices[0].message.content` with fallback to `reasoning_content`.

---

## 5. 4-Stage Multi-Agent Pipeline & Stealth Distillation (`src/trading_agents.rs`)

1. **News & Memory Context:** Fetches up to 3 Yahoo Finance RSS headlines (`fetch_yahoo_headlines`, never using Yahoo price data) and loads recent `agent_memory.json` entries normalized via `to_us_ticker`.
2. **Stage 1 — Technical Analyst:** Evaluates OHLCV window, last close, `JepaForecast` (`direction`, `predicted_return_score`, `regime_surprise`, `confidence`), and recent news.
3. **Stage 2 — Bull & Bear Researchers:** Argue asymmetric upside vs downside risks from the Technical Analyst summary.
4. **Stage 3 — Risk Manager:** Enforces `1.0x` zero-leverage sizing, stop-loss, take-profit, and trailing-ATR discipline.
5. **Stage 4 — Portfolio Manager:** Outputs final `BUY`, `SELL`, or `HOLD` with a 2-sentence rationale; persisted to `agent_memory.json` (capped at 50 entries).
6. **AI Parameter Seeding & Stealth Observer:** `trigger_ai_param_seeds_if_stale` caches bounded `StrategyParams` proposals in `strategies/<SYMBOL_SLUG>/ai_opti_seeds.json` (24h TTL). A detached background thread (`apply_cooling_qos`) distills each report into a 1-sentence plain-ASCII lesson appended to `local_reasoning_adapter.jsonl`.

---

## 6. Replication Guide (Step-by-Step Setup)

### Step 1: Clone & Configure Environment
```sh
git clone https://github.com/PahtrikProper/JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING.git
cd JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING
cp .env.example .env
```

### Step 2: Configure Any Subset of Providers
1. **Local Obliterated LLM / `multi-model-ai-gateway` (Port `8080`)**:
   Run any OpenAI-compatible local server (`mlx_lm.server`, Ollama, LM Studio, or `multi-model-ai-gateway`) on `http://127.0.0.1:8080/v1` and set `LOCAL_LLM_URL` / `LOCAL_LLM_MODEL`.
2. **Apple Intelligence (`apple-ai-bridge`)**:
   Expose `apple-ai-bridge` on `http://127.0.0.1:8080/v1` (model `apple-ai`) or override `APPLE_AI_URL` / `APPLE_AI_MODEL`.
3. **NVIDIA NIM Free Tier**:
   Generate a key at <https://build.nvidia.com/> and export `NVIDIA_API_KEY="nvapi-..."`, or store it in macOS Keychain:
   ```sh
   security add-generic-password -a "$USER" -s "NVIDIA_API_KEY" -w "nvapi-YOUR-KEY"
   ```
4. **Google Gemini**:
   Generate a key at <https://aistudio.google.com/apikey> and export `GEMINI_API_KEY="..."`.
5. **Antigravity Delegation (`antigravity-bridge`)**:
   Run `antigravity-bridge` on `http://127.0.0.1:8787/agy` (or override `AGY_URL` / `AGY_MODEL`).

---

## 7. Environment Variables & JSON Configuration Reference

| Variable | Default | Used By | Description |
|---|---|---|---|
| `LOCAL_LLM_URL` | `http://127.0.0.1:8080/v1` | `HydraConfig` | Local OpenAI-compatible base URL |
| `LOCAL_LLM_MODEL` | `local-model` | `HydraConfig` | Local model identifier |
| `LOCAL_LLM_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for local gateway |
| `APPLE_AI_URL` | `http://127.0.0.1:8080/v1` | `HydraConfig` | `apple-ai-bridge` base URL |
| `APPLE_AI_MODEL` | `apple-ai` | `HydraConfig` | `apple-ai-bridge` model name |
| `APPLE_AI_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for Apple AI bridge |
| `NVIDIA_API_KEY` | *(Keychain fallback)* | `HydraRouter`, `AgentLlmConfig` | NVIDIA NIM API key |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | `HydraConfig` | NVIDIA NIM base URL |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | `HydraConfig` | Default balanced NVIDIA NIM model |
| `NVIDIA_FAST_MODEL` | `nvidia/nemotron-3.5-bolt-e4b` | `HydraConfig` | Fast-tier NVIDIA NIM model (`surprise < 0.25 && conf < 0.50`) |
| `NVIDIA_BALANCED_MODEL` | *(uses `NVIDIA_MODEL`)* | `HydraConfig` | Balanced-tier NVIDIA NIM model |
| `NVIDIA_HARD_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `HydraConfig` | Hard-tier NVIDIA NIM model (`surprise >= 0.65` or `>= p90`) |
| `GEMINI_API_KEY` | *(none)* | `HydraRouter` | Google Gemini API key |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | `HydraConfig` | Gemini API base URL |
| `GEMINI_MODEL` | `gemini-2.5-flash` | `HydraConfig` | Gemini model name |
| `AGY_URL` | `http://127.0.0.1:8787/agy` | `HydraConfig` | `antigravity-bridge` base URL |
| `AGY_MODEL` | `agy-coordinator` | `HydraConfig` | Antigravity coordinator model |
| `AGY_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for AGY bridge |
| `HYDRA_PREFER_LOCAL` | `true` | `HydraConfig` | Prefer local endpoints when JEPA surprise is low |
| `TRADING_AGENT_BASE_URL` | `http://127.0.0.1:8080/v1` | `AgentLlmConfig` | Explicit OpenAI-compatible URL (overrides `NVIDIA_API_KEY` when set) |
| `TRADING_AGENT_API_KEY` | *(none)* | `AgentLlmConfig` | Optional bearer token for `TRADING_AGENT_BASE_URL` |
| `TRADING_AGENT_MODEL` | `nvidia/nemotron-3.5-bolt-e4b` / `antigravity-agent` | `AgentLlmConfig` | Model override for 4-stage pipeline |
| `TRADING_AGENT_LOCAL_URL` | *(uses `AgentLlmConfig`)* | Stealth Observer | Dedicated local endpoint for distillation |
| `TRADING_AGENT_LOCAL_MODEL` | `antigravity-agent` | Stealth Observer | Model for `local_reasoning_adapter.jsonl` |

See [`hydra_config.example.json`](hydra_config.example.json) for the full JSON schema loadable via `HydraConfig::from_json_file`.

---

## 8. Persisted State & Runtime Artifacts

All runtime artifacts are ignored by `.gitignore`:
- `jepa_weights.json`: Per-symbol $8 \times 8$ transition matrix `W` and `last_trained_ts` for incremental bar updates.
- `agent_memory.json`: Rolling buffer (max `50` entries) of ticker-normalized Portfolio Manager calls.
- `local_reasoning_adapter.jsonl`: Append-only 1-sentence plain-ASCII regime/risk lessons distilled in the background.
- `strategies/<SYMBOL_SLUG>/ai_opti_seeds.json`: Cached bounded `StrategyParams` proposals (`lookback` clamped `8..=64`, ATR multipliers clamped).

---

## 9. Operational Runbook, Diagnostics & Verification

```sh
# 1. Format, lint, and run deterministic offline unit tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# 2. Run offline JEPA + Hydra routing + circuit-breaker simulation
cargo run --example jepa_and_hydra_routing

# 3. Run live Hydra chat completion + AI seed parsing + 4-stage agent pipeline
cargo run --example multi_agent_pipeline

# 4. Run live end-to-end smoke test (requires NVIDIA_API_KEY + internet for Yahoo RSS)
cargo test -- --ignored live_native_agents_smoke_test
```

---

## 10. Function-by-Function Annotated Reference

### 10.1 `src/lib.rs` — Core Primitives & Symbol Normalization
- `Bar::new(ts, open, high, low, close, volume)`: Constructs an OHLCV bar.
- `to_qfex_symbol(symbol)` / `from_qfex_symbol(symbol)`: Normalizes between `"NVDA"`, `"US.NVDA"`, `"NVDA US Equity"`, and `"NVDA-USD"`.
- `symbol_slug(symbol)`: Filesystem-safe lowercase slug for `strategies/<slug>/` directories.
- `read_nvidia_api_key()`: Resolves `NVIDIA_API_KEY` from environment variables or macOS Keychain (`NVIDIA_API_KEY`, `nvidia-api-key`, `multi-model-ai-gateway`).
- `apply_cooling_qos()`: Advisory background QoS helper for stealth worker threads.

### 10.2 `src/jepa.rs` — Self-Supervised 8-D JEPA
- `dct_rhythm(log_rets)` *(private)*: Computes $\tanh$-scaled 1st and 2nd DCT-II coefficients (low-frequency trend and high-frequency chop).
- `encode_bar(bar, prev_close, avg_vol, dct)` *(private)*: Maps an OHLCV bar + 10-bar DCT rhythm into `[-1, 1]^8`.
- `evaluate_jepa(bars)` / `evaluate_jepa_with_dir(bars, dir, symbol)`: Trains or incrementally updates the $8 \times 8$ linear predictor `W` on unseen closed bars (`ts > last_trained_ts`), persists `jepa_weights.json`, and returns `Option<JepaForecast>`.
- `evaluate_jepa_causal_mask(candles)`: $O(N)$ strictly causal per-bar allow mask (`false` only when JEPA predicts `"BEARISH"` with `predicted_return_score < -0.002`).

### 10.3 `src/hydra.rs` — Hydra Auto-Router & Circuit Breaker
- `HydraConfig::from_json_file(path)`: Loads a `HydraConfig` JSON file (such as `hydra_config.example.json`).
- `HydraRouter::new(config)`: Initializes router state and empty per-provider `ProviderHealth` table.
- `HydraRouter::is_healthy(kind, now)`: Returns `false` while `now < tripped_until`.
- `HydraRouter::record_success(kind)` / `HydraRouter::record_failure(kind, now)`: Updates consecutive failure counts and trips the circuit breaker after `max_consecutive_failures`.
- `HydraRouter::is_high_conviction_regime(jepa)`: Evaluates confidence (`>= 0.70`) and surprise (`>= 0.65` or `>= surprise_p90`) escalation thresholds.
- `HydraRouter::select_nvidia_model(jepa)`: Selects Fast (`bolt-e4b`), Balanced (`lightning-30b-a3b`), or Hard (`super-vl-120b-a12b`) Nemotron 3.5 tier.
- `HydraRouter::route_chain(jepa, now)`: Computes the ordered, healthy `Vec<ProviderEndpoint>` failover chain.
- `HydraRouter::chat_completion(system, user, jepa)`: Executes chat completion across `route_chain`, handling OpenAI/Gemini URL normalization, bearer keys, `enable_thinking`, `reasoning_content` fallback, and circuit-breaker updates.

### 10.4 `src/trading_agents.rs` — 4-Stage Pipeline & Stealth Observer
- `to_us_ticker(symbol)`: Delegates to `from_qfex_symbol` to normalize ticker strings.
- `fetch_yahoo_headlines(ticker, max_items)`: Fetches up to `max_items` Yahoo Finance RSS headlines (never price/candle data).
- `sanitize_plain_text(input)`: Strips non-ASCII/control characters for clean plain-ASCII distillation logs.
- `load_agent_memory(dir, ticker)` / `save_agent_memory(dir, entry)`: Reads/writes ticker-normalized `agent_memory.json` (max 50 entries).
- `parse_agent_stance(decision)` / `latest_agent_decision(dir, ticker)`: Parses `BUY` / `SELL` / `HOLD` stance from stored Portfolio Manager decisions.
- `load_cached_ai_param_seeds(dir, symbol)` / `parse_ai_param_seeds_json(raw)` / `trigger_ai_param_seeds_if_stale(...)`: Parses, clamps, and caches bounded `StrategyParams` proposals in `ai_opti_seeds.json`.
- `trigger_background_agent_if_stale(...)`: Non-blocking background launcher for the 4-stage pipeline with `OnceLock` deduplication.
- `run_native_agents(ticker, context, bars, jepa)` / `run_native_agents_with_dir(...)`: Runs the 4-stage pipeline using `AgentLlmConfig::default()`.
- `run_native_agents_with_hydra(router, dir, ticker, context, bars, jepa)`: Runs the 4-stage pipeline routed directly through `HydraRouter`, persisting memory and spawning stealth distillation.
