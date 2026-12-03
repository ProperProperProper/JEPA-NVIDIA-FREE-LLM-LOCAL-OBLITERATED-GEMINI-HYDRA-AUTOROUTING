# JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING

[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![Crate](https://img.shields.io/badge/Crate-jepa--hydra--router-blue.svg)](Cargo.toml)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-green.svg)](Cargo.toml)

Standalone Rust library crate (`jepa-hydra-router`, edition `2024`) extracted from `US-QFEX-Alpha-Momentum-Trader` for **self-supervised 8-D JEPA latent market-state prediction**, **JEPA-regime-aware multi-provider LLM auto-routing with circuit-breaker failover (`HydraRouter`)**, and a **4-stage quantitative multi-agent pipeline** across **Local Obliterated MLX/OpenAI gateways**, **Apple Intelligence (`apple-ai-bridge`)**, **NVIDIA NIM**, **Google Gemini**, and **Antigravity (`antigravity-bridge`)**.

## Requirements

Rust `1.85` or newer (edition `2024`), `cargo`, and outbound HTTPS access for remote providers (`NvidiaNim`, `Gemini`, and Yahoo Finance RSS headlines). Local inference (`LocalObliterated`, `AppleAi`, `AgyDelegation`) runs offline on `127.0.0.1`. On macOS, `NVIDIA_API_KEY` is also resolved automatically from the system Keychain via `/usr/bin/security`.

## Key Features

- **Self-Supervised 8-D JEPA (`src/jepa.rs`)**: Encodes OHLCV bars into an 8-D latent vector (log return, range, body, upper/lower wicks, causal volume ratio, and 10-bar DCT-II frequency rhythm), learns an online $8 \times 8$ transition matrix $W$ with $\eta = 0.05$, L2 decay $\lambda = 10^{-4}$, and an elastic $0.5 \cdot I_8$ identity anchor, enforces a VICReg-style variance floor ($\text{Var}(\hat{y}_0) < 10^{-8}$), persists per-symbol weights to `jepa_weights.json`, and provides an $O(N)$ strictly causal backtest entry mask (`evaluate_jepa_causal_mask`).
- **Hydra Auto-Router (`src/hydra.rs`)**: JEPA-regime-aware router and circuit-breaker failover across 5 providers (`LocalObliterated` -> `AppleAi` -> `NvidiaNim` -> `Gemini` -> `AgyDelegation`), automatically escalating remote frontier models on high JEPA surprise/conviction, selecting between NVIDIA NIM Fast (`bolt-e4b`), Balanced (`lightning-30b-a3b`), and Hard (`super-vl-120b-a12b`) tiers, and tripping a 120s circuit breaker after 2 consecutive failures.
- **4-Stage Quantitative Agent Pipeline (`src/trading_agents.rs`)**: `Technical Analyst` -> `Bull & Bear Researchers` -> `Risk Manager` -> `Portfolio Manager` with Yahoo Finance RSS headline injection (up to 5 headlines, never price data), `enable_thinking: false`, `max_tokens: 256`, ticker-normalized `agent_memory.json` (50-entry rolling cap), bounded AI parameter seeding (`ai_opti_seeds.json`), and non-blocking stealth distillation into `local_reasoning_adapter.jsonl`.
- **Simulation-to-Live Parity**: `run_native_agents_with_hydra` wires `HydraRouter` directly into the 4-stage pipeline, while `evaluate_jepa_causal_mask` mirrors the live `BEARISH` (`score < -0.002`) entry veto with zero future-bar lookahead.

## Quick start

```sh
git clone https://github.com/PahtrikProper/JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING.git
cd JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING
cp .env.example .env
cargo test
cargo run --example jepa_and_hydra_routing
```

For live Hydra + 4-stage multi-agent execution (with `NVIDIA_API_KEY`, `GEMINI_API_KEY`, or `TRADING_AGENT_BASE_URL` configured):

```sh
cargo run --example multi_agent_pipeline
```

## Safety and limitations

Review `.env`, `hydra_config.example.json`, and provider rate/usage limits before enabling remote inference. Never commit `.env`, `jepa_weights.json`, `agent_memory.json`, or `local_reasoning_adapter.jsonl` (all ignored in `.gitignore`). Quantitative forecasts, agent decisions, and AI parameter seeds are experimental research tools and **not financial advice**.

---

> **Benchmark:** Structured after institutional event-driven trading systems (NautilusTrader-style separation of **Domain Primitives**, **World Model**, **Routing & Circuit-Breaker Control Plane**, **Multi-Agent Pipeline**, and **Persistence**), documenting every data contract, invariant, mathematical formula, state transition, environment variable, and public function in `jepa-hydra-router`.

---

## Table of Contents
1. [System Architecture & Concurrency Model](#1-system-architecture--concurrency-model)
2. [Domain Types & Data Contracts](#2-domain-types--data-contracts)
3. [Provider Matrix, Endpoints & Environment Variables](#3-provider-matrix-endpoints--environment-variables)
4. [Self-Supervised 8-D JEPA (`src/jepa.rs`)](#4-self-supervised-8-d-jepa-srcjepars)
5. [Hydra Auto-Router & Circuit Breaker (`src/hydra.rs`)](#5-hydra-auto-router--circuit-breaker-srchydrars)
6. [4-Stage Multi-Agent Pipeline & Stealth Distillation (`src/trading_agents.rs`)](#6-4-stage-multi-agent-pipeline--stealth-distillation-srctrading_agentsrs)
7. [Examples & Configuration Patterns](#7-examples--configuration-patterns)
8. [Operational Runbook, Diagnostics & Verification](#8-operational-runbook-diagnostics--verification)
9. [Function-by-Function Annotated Reference](#9-function-by-function-annotated-reference)

---

## 1. System Architecture & Concurrency Model

### 1.1 Crate & Module Topology
```
jepa-hydra-router (src/lib.rs) ──► Bar, EntryMode, ExitMode, StrategyParams, symbol normalizers, Keychain reader
  ├── src/jepa.rs              ──► 8-D latent encoder, 10-bar DCT-II rhythm, online W predictor, VICReg guard, causal mask
  ├── src/hydra.rs             ──► ProviderKind, HydraConfig, HydraRouter, JEPA regime escalation, circuit breaker
  └── src/trading_agents.rs    ──► AgentLlmConfig, Yahoo RSS, 4-stage pipeline, AI opti seeds, stealth observer
```

### 1.2 End-to-End Dataflow
```
OHLCV Bars (&[Bar])
  └─▶ [ 8-D JEPA (src/jepa.rs) ]
        │  JepaForecast { direction, predicted_return_score, regime_surprise, surprise_p90, confidence }
        ▼
      [ HydraRouter (src/hydra.rs) ]
        ├─ Calm / low-surprise & prefer_local_on_low_surprise=true:
        │    LocalObliterated (1) ─▶ AppleAi (2) ─▶ NvidiaNim (3) ─▶ Gemini (4) ─▶ AgyDelegation (5)
        └─ High surprise (>=0.65 or >=p90) or confidence >=0.70 or prefer_local_on_low_surprise=false:
             NvidiaNim (Fast/Balanced/Hard) ─▶ Gemini ─▶ AgyDelegation ─▶ AppleAi ─▶ LocalObliterated
        │
        ▼  (per-provider ProviderHealth: max_consecutive_failures=2 -> 120s cooldown)
      [ 4-Stage Multi-Agent Pipeline (src/trading_agents.rs) ]
        1. Technical Analyst   (QFEX-normalized context + up to 5 Yahoo RSS headlines)
        2. Bull Researcher     + Bear Researcher (3-bullet continuation vs. false-breakout/SL risk)
        3. Risk Manager        (24x7, 1.0x zero leverage, 10 bps taker fees, SL/TP/trailing + adapter lessons)
        4. Portfolio Manager   (BUY / SELL / HOLD + 2-sentence plain-ASCII rationale)
        │
        ├─▶ agent_memory.json                          (ticker-normalized, rolling 50-entry cap)
        ├─▶ strategies/<SYMBOL_SLUG>/ai_opti_seeds.json (8-12 bounded StrategyParams proposals)
        └─▶ Stealth Observer (detached thread, QoS) ─▶ local_reasoning_adapter.jsonl
```

### 1.3 Threading & Execution Isolation
- **Synchronous Blocking HTTP (`reqwest::blocking`):** Both `HydraRouter::chat_completion` (connect timeout `5s`, request timeout `45s`) and `trading_agents::chat_completion` (`45s` local / `90s` NVIDIA NIM) use `reqwest::blocking::Client` with `rustls-tls`, requiring zero async Tokio runtime in callers.
- **In-Flight Concurrency Caps (`OnceLock<Mutex<HashSet<String>>>`):**
  - `AGENT_INFLIGHT` and `SEED_INFLIGHT` deduplicate per normalized `to_qfex_symbol(symbol)` and cap concurrent background threads to **at most 2** per pool (`guard.len() >= 2`).
- **Test-Mode Guard:** `trigger_ai_param_seeds_if_stale` immediately returns `false` when `cfg!(test)` is true so unit tests never spawn background network threads.
- **Advisory QoS Hook:** Background worker threads (`trigger_ai_param_seeds_if_stale`, `trigger_background_agent_if_stale`, `spawn_stealth_observer`) call `crate::apply_cooling_qos()` (a no-op in standalone builds that host macOS apps override to pin threads to Apple Silicon Efficiency cores).

---

## 2. Domain Types & Data Contracts

### 2.1 Core Market & Strategy Primitives (`src/lib.rs`)
- **`Bar`** (`#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]`): `{ ts: i64, open: f64, high: f64, low: f64, close: f64, volume: f64 }`, constructed via `Bar::new(...)`.
- **`EntryMode`** (`#[serde(rename_all = "snake_case")]`): `AnyGridCross` (`#[default]`), `TopBreakout`, `UpperHalfCross`, `LowerHalfCross`.
- **`ExitMode`** (`#[serde(rename_all = "snake_case")]`): `AnyGridCrossDown` (`#[default]`), `TopBreakdown`, `BottomBreakdown`, `LowerHalfBreakdown`.
- **`StrategyParams`** & AI Clamping Bounds (`clamp_strategy_params`):

| Field | Type | Default | AI Seed Clamp Bounds | Non-Finite Fallback |
|---|---|---|---|---|
| `grid_lookback` | `usize` | `45` | `5..=120` | *(u64 required)* |
| `grid_intervals` | `usize` | `4` | `2..=20` | `4` (if missing) |
| `entry_mode` | `EntryMode` | `AnyGridCross` | 4 enum variants | `TopBreakout` (custom parser) |
| `exit_mode` | `ExitMode` | `AnyGridCrossDown` | 4 enum variants | `TopBreakdown` (custom parser) |
| `stop_loss_pct` | `f64` | `0.02` | `0.004..=0.12` | `0.03` |
| `take_profit_pct` | `f64` | `0.03` | `0.004..=0.18` | `0.02` |
| `trailing_activation_pct` | `f64` | `0.0` | `0.0..=0.10` | `0.0` |
| `trailing_stop_pct` | `f64` | `0.0` | `0.0..=0.10` | `0.0` |

- **Symbol Normalizers (`src/lib.rs`, `src/trading_agents.rs`):**
  - `to_qfex_symbol("NVDA US Equity")` -> `"NVDA-USD"` (strips `" US EQUITY"` / `" EQUITY"`, appends `"-USD"` if absent).
  - `from_qfex_symbol("US.NVDA")` / `to_us_ticker("MRNA-USD US Equity")` -> `"NVDA"` / `"MRNA"` (strips `"US."`, `" US EQUITY"` / `" EQUITY"`, and `"-USD"`).
  - `symbol_slug("MRNA-USD")` -> `"MRNA_USD"` (ASCII alphanumeric uppercased; all other characters replaced with `'_'`).

### 2.2 JEPA, Hydra & Multi-Agent Contracts
- **`JepaForecast`** (`src/jepa.rs`): `{ direction: &'static str, predicted_return_score: f64, regime_surprise: f64, surprise_p90: f64, confidence: f64 }`.
- **`ProviderKind`** (`src/hydra.rs`, `#[serde(rename_all = "snake_case")]`): `LocalObliterated`, `AppleAi`, `NvidiaNim`, `Gemini`, `AgyDelegation`.
- **`ProviderEndpoint`** (`src/hydra.rs`): `{ kind: ProviderKind, enabled: bool, base_url: String, model: String, max_tokens: u32, enable_thinking: bool, priority: u8 }`.
- **`HydraConfig`** (`src/hydra.rs`): `{ endpoints: Vec<ProviderEndpoint>, nvidia_fast_model: String, nvidia_balanced_model: String, nvidia_hard_model: String, circuit_breaker_cooldown_secs: u64, max_consecutive_failures: u32, prefer_local_on_low_surprise: bool }`.
- **`HydraResponse`** (`src/hydra.rs`): `{ provider: ProviderKind, model: String, content: String }`.
- **`AgentLlmConfig`** (`src/trading_agents.rs`): `{ base_url: String, api_key: Option<String>, model: String, timeout_secs: u64 }`.
- **`AgentStance`** (`src/trading_agents.rs`): `Buy` (`"BUY"` | `"LONG"`), `Sell` (`"SELL"` | `"SHORT"` | `"AVOID"`), `Hold` (all other leading tokens).
- **`AgentMemoryEntry`** (`src/trading_agents.rs`): `{ ticker: String, timestamp: String, decision: String }`.
- **`AgentReport`** (`src/trading_agents.rs`): `{ ticker: String, technical: String, bull_case: String, bear_case: String, risk_review: String, decision: String }`.

### 2.3 Persistent Runtime Files
All runtime artifacts are ignored by `.gitignore` and stored under the caller-supplied `dir: &Path` (or current working directory when `dir` is `None`):

| File | Writer | Reader | Key Fields & Invariants |
|---|---|---|---|
| `jepa_weights.json` | `save_weights` | `load_weights` | `weights: HashMap<String, [[f64; 8]; 8]>`, `last_trained_ts: HashMap<String, i64>` (keyed by `to_qfex_symbol`; only bars with `ts > last_trained_ts` update $W$) |
| `agent_memory.json` | `save_agent_memory` | `load_agent_memory`, `latest_agent_decision` | JSON array of `AgentMemoryEntry`, rolling cap of **50** entries; `load_agent_memory` filters by `to_qfex_symbol` and returns up to **3** newest entries |
| `strategies/<SYMBOL_SLUG>/ai_opti_seeds.json` | `trigger_ai_param_seeds_if_stale` | `load_cached_ai_param_seeds` | `{ timestamp, jepa_direction, jepa_confidence, params: Vec<StrategyParams> }` (up to **12** clamped seeds, TTL-checked via `max_age_secs`) |
| `local_reasoning_adapter.jsonl` | `spawn_stealth_observer` | `load_adapter_lessons` | Append-only JSONL `{ timestamp, ticker, source_model, decision, distilled_pattern }`; filters out contaminated patterns (`"Raw decision:"`, `"structural gate"`, `"strictly mandates"`) |

---

## 3. Provider Matrix, Endpoints & Environment Variables

### 3.1 Five-Provider `ProviderKind` Matrix (`HydraConfig::default()`)
| `ProviderKind` | Priority | Default `base_url` | Default `model` | `max_tokens` | `enable_thinking` | Auth Key Env / Skip Rule | Wire Path (`completions_url`) |
|---|---|---|---|---|---|---|---|
| `LocalObliterated` | `1` | `http://127.0.0.1:8080/v1` | `local-model` | `256` | `false` | `LOCAL_LLM_API_KEY` *(optional)* | `{base}/chat/completions` + `chat_template_kwargs` |
| `AppleAi` | `2` | `http://127.0.0.1:8080/v1` | `apple-ai` | `256` | `false` | `APPLE_AI_API_KEY` *(optional)* | `{base}/chat/completions` |
| `NvidiaNim` | `3` | `https://integrate.api.nvidia.com/v1` | `nvidia/nemotron-3.5-lightning-30b-a3b` | `256` | `false` | `NVIDIA_API_KEY` or Keychain; **skipped if `None`** | `{base}/chat/completions` + `chat_template_kwargs` |
| `Gemini` | `4` | `https://generativelanguage.googleapis.com/v1beta` | `gemini-2.5-flash` | `256` | `false` | `GEMINI_API_KEY`; **skipped if `None`** | `{base}/openai/chat/completions` *(if not ending in `/openai`)* |
| `AgyDelegation` | `5` | `http://127.0.0.1:8787/agy` | `agy-coordinator` | `512` | `false` | `AGY_API_KEY` *(optional)* | `{base}/chat/completions` |

- **macOS Keychain Fallback (`read_nvidia_api_key`):** When `NVIDIA_API_KEY` is unset or blank, `src/lib.rs` queries `/usr/bin/security find-generic-password -s <service> -w` across services `["NVIDIA_API_KEY", "nvidia-api-key", "multi-model-ai-gateway"]`.
- **`AgentLlmConfig::default()` Precedence:**
  1. If `TRADING_AGENT_BASE_URL` is non-empty -> uses it with `TRADING_AGENT_API_KEY`, `TRADING_AGENT_MODEL` (default `"antigravity-agent"`), `timeout_secs: 45`.
  2. Else if `read_nvidia_api_key()` succeeds -> uses `https://integrate.api.nvidia.com/v1`, `TRADING_AGENT_MODEL` (default `"nvidia/nemotron-3.5-bolt-e4b"`), `timeout_secs: 90`.
  3. Else -> falls back to `http://127.0.0.1:8080/v1`, `TRADING_AGENT_API_KEY`, `TRADING_AGENT_MODEL` (default `"antigravity-agent"`), `timeout_secs: 45`.

### 3.2 Complete Environment Variables Reference
| Variable | Default | Consumer | Purpose |
|---|---|---|---|
| `LOCAL_LLM_URL` | `http://127.0.0.1:8080/v1` | `HydraConfig` | Local OpenAI-compatible server base URL |
| `LOCAL_LLM_MODEL` | `local-model` | `HydraConfig` | Local model identifier |
| `LOCAL_LLM_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for `LocalObliterated` |
| `APPLE_AI_URL` | `http://127.0.0.1:8080/v1` | `HydraConfig` | `apple-ai-bridge` base URL |
| `APPLE_AI_MODEL` | `apple-ai` | `HydraConfig` | `apple-ai-bridge` model name |
| `APPLE_AI_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for `AppleAi` |
| `NVIDIA_API_KEY` | *(Keychain fallback)* | `HydraRouter`, `AgentLlmConfig` | NVIDIA NIM API key (`nvapi-...`) |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | `HydraConfig` | NVIDIA NIM OpenAI-compatible base URL |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | `HydraConfig` | Default NVIDIA NIM model & fallback for `NVIDIA_BALANCED_MODEL` |
| `NVIDIA_FAST_MODEL` | `nvidia/nemotron-3.5-bolt-e4b` | `HydraConfig` | Fast-tier NVIDIA NIM model |
| `NVIDIA_BALANCED_MODEL` | *(uses `NVIDIA_MODEL`)* | `HydraConfig` | Balanced-tier NVIDIA NIM model |
| `NVIDIA_HARD_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | `HydraConfig` | Hard-tier NVIDIA NIM model |
| `GEMINI_API_KEY` | *(none)* | `HydraRouter` | Google Gemini API key |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | `HydraConfig` | Gemini API base URL |
| `GEMINI_MODEL` | `gemini-2.5-flash` | `HydraConfig` | Gemini model name |
| `AGY_URL` | `http://127.0.0.1:8787/agy` | `HydraConfig` | `antigravity-bridge` base URL |
| `AGY_MODEL` | `agy-coordinator` | `HydraConfig` | Antigravity coordinator model |
| `AGY_API_KEY` | *(none)* | `HydraRouter` | Optional bearer token for `AgyDelegation` |
| `HYDRA_PREFER_LOCAL` | `true` | `HydraConfig` | `0` / `false` / `no` disables local preference on calm regimes |
| `TRADING_AGENT_BASE_URL` | *(none)* | `AgentLlmConfig`, `trigger_*` | Explicit agent endpoint (overrides `NVIDIA_API_KEY` precedence) |
| `TRADING_AGENT_API_KEY` | *(none)* | `AgentLlmConfig` | Optional bearer token for `TRADING_AGENT_BASE_URL` |
| `TRADING_AGENT_MODEL` | `nvidia/nemotron-3.5-bolt-e4b` / `antigravity-agent` | `AgentLlmConfig` | Model override for 4-stage pipeline & AI seeds |
| `TRADING_AGENT_LOCAL_URL` | *(falls back to `AgentLlmConfig`)* | `spawn_stealth_observer` | Dedicated local endpoint for background distillation |
| `TRADING_AGENT_LOCAL_MODEL` | `antigravity-agent` | `spawn_stealth_observer` | Model name for `local_reasoning_adapter.jsonl` |

---

## 4. Self-Supervised 8-D JEPA (`src/jepa.rs`)

### 4.1 8-D Latent State Encoding (`encode_bar` & `dct_rhythm`)
Requires `bars.len() >= 6` (otherwise `evaluate_jepa` / `evaluate_jepa_with_dir` returns `None`). Each bar $t \ge 1$ is encoded relative to `prev_close` ($b = \max(C_{t-1}, 10^{-6})$) and average volume $\bar{V}$ into $z_t \in [-1, 1]^8$:

| Dim | Feature | Exact Formula |
|---|---|---|
| `0` | Log return | $\tanh\left(\ln\left(\max\left(\frac{C_t}{b},\, 10^{-6}\right)\right)\right)$ |
| `1` | Normalized range | $\tanh\left(\frac{\max(H_t - L_t,\, 10^{-6})}{b}\right)$ |
| `2` | Candle body | $\tanh\left(\frac{C_t - O_t}{b}\right)$ |
| `3` | Upper wick | $\tanh\left(\frac{\max(H_t - \max(O_t, C_t),\, 0)}{b}\right)$ |
| `4` | Lower wick | $\tanh\left(\frac{\max(\min(O_t, C_t) - L_t,\, 0)}{b}\right)$ |
| `5` | Volume ratio | $\frac{\text{clamp}(V_t / \bar{V},\, 0.0,\, 5.0)}{5.0} - 0.2$ *(or `0.0` if $\bar{V} \le 0$)* |
| `6` | DCT-II low-freq trend | $\tanh\left(\sqrt{\frac{2}{n}} \sum_{k=0}^{n-1} r_k \cos\left(\frac{\pi (k + 0.5)}{n}\right)\right)$ over last $\le 10$ log returns |
| `7` | DCT-II high-freq chop | $\tanh\left(\sqrt{\frac{2}{n}} \sum_{k=0}^{n-1} r_k \cos\left(\frac{2\pi (k + 0.5)}{n}\right)\right)$ over last $\le 10$ log returns |

### 4.2 Online $W$ Update, Elastic Identity Anchor & VICReg Guard
- **Initialization:** $W^{(0)} = 0.5 \cdot I_8$ (`identity_anchor()`), or loaded from `jepa_weights.json` for `to_qfex_symbol(symbol)`.
- **Online Step (`step_jepa_online`):** Given transition $(x, y) = (z_t, z_{t+1})$ with `target_ts = bars[t + 2].ts`:
  $$\hat{y}_i = \sum_{j=0}^{7} W_{i,j} x_j, \qquad e_i = y_i - \hat{y}_i, \qquad \text{surprise} = \sqrt{\frac{1}{8}\sum_{i=0}^{7} e_i^2}$$
  When `should_update` is true (`last_ts.is_none_or(|lts| target_ts > lts)`), weights update with $\eta = 0.05$, $\lambda = 10^{-4}$, and elastic anchor $a_{i,j} = 0.5\,\delta_{i,j}$:
  $$W_{i,j} \leftarrow \text{clamp}\Big(W_{i,j} + 0.05 \big(e_i x_j - 0.0001\,(W_{i,j} - a_{i,j})\big),\; -2.0,\; 2.0\Big)$$
- **VICReg-Style Collapse Guard:** Tracks mean and variance of $\hat{y}_0$ across all transitions. If $\text{Var}(\hat{y}_0) < 10^{-8}$, forces `direction = "NEUTRAL"`, `predicted_return_score = 0.0`, `confidence = 0.05`.
- **Direction & Confidence:**
  - `score` = $\sum_{j=0}^{7} W_{0,j} z_{T,j}$ (when not collapsed).
  - `direction`: `"BULLISH"` if `score > 0.002`, `"BEARISH"` if `score < -0.002`, else `"NEUTRAL"`.
  - `confidence`: $\text{clamp}\left(\frac{1}{1 + 4 \cdot \text{last\_surprise}},\, 0.05,\, 0.99\right)$.
  - `surprise_p90`: 90th percentile (`surprises[((len * 0.90) as usize).min(len - 1)]`) of sorted transition errors.

### 4.3 Strictly Causal Backtest Mask (`evaluate_jepa_causal_mask`)
Computes a `Vec<bool>` in a single $O(N)$ pass using **prefix-only** average volume (`prefix_vol / (k + 1)`) and updating $W$ only on past transitions before scoring bar `k` (`k >= 5`):
- Returns `true` when `candles.len() < 6`, `k < 5`, `collapsed` (`pred_var < 1e-8`), or `next_pred_0 >= -0.002`.
- Returns `false` (entry veto) **only** when `next_pred_0 < -0.002` (`BEARISH`), matching live entry gating with zero future-bar lookahead.

---

## 5. Hydra Auto-Router & Circuit Breaker (`src/hydra.rs`)

### 5.1 Regime Escalation & NVIDIA NIM Model Tiering
- **High-Conviction / High-Surprise Escalation (`is_high_conviction_regime`):**
  Returns `true` if:
  `confidence >= 0.70 || regime_surprise >= 0.65 || (surprise_p90 > 0.0 && regime_surprise >= surprise_p90)`
- **Routing Order (`route_chain`):**
  - **Calm Regime (`!is_high_conviction_regime && prefer_local_on_low_surprise`):** Sorted by ascending `priority` (`LocalObliterated(1)` -> `AppleAi(2)` -> `NvidiaNim(3)` -> `Gemini(4)` -> `AgyDelegation(5)`).
  - **Escalated Regime (high conviction/surprise OR `!prefer_local_on_low_surprise`):** Remote/frontier backends first (`NvidiaNim` -> `Gemini` -> `AgyDelegation` -> `AppleAi` -> `LocalObliterated`).
- **NVIDIA NIM Tier Selection (`select_nvidia_model`):**
  - **Hard** (`nvidia_hard_model`, default `nvidia/nemotron-3.5-super-vl-120b-a12b`): `regime_surprise >= 0.65 || (surprise_p90 > 0.0 && regime_surprise >= surprise_p90)`
  - **Fast** (`nvidia_fast_model`, default `nvidia/nemotron-3.5-bolt-e4b`): `regime_surprise < 0.25 && confidence < 0.50`
  - **Balanced** (`nvidia_balanced_model`, default `nvidia/nemotron-3.5-lightning-30b-a3b`): all other regimes or `jepa == None`.

### 5.2 Circuit-Breaker State Machine (`ProviderHealth`)
```
[HEALTHY (consecutive_failures = 0, tripped_until = None)]
  ├─ chat_completion() returns non-empty content (or reasoning_content)
  │    └─ record_success() -> reset consecutive_failures = 0, tripped_until = None
  └─ HTTP error / non-2xx / invalid JSON / empty content
       └─ record_failure(): consecutive_failures += 1
            ├─ < max_consecutive_failures (default 2): remain HEALTHY, fail over to next endpoint
            └─ >= max_consecutive_failures (default 2):
                 └─▶ [TRIPPED (tripped_until = now + 120s)]
                       ├─ now < tripped_until: is_healthy() == false (excluded from route_chain)
                       └─ now >= tripped_until: is_healthy() == true (auto-recovered for next call)
```
Note: `NvidiaNim` and `Gemini` endpoints with no resolved API key are skipped *without* calling `record_failure`.

### 5.3 HTTP Wire Contract (`chat_completion`)
- Sends `POST` with `temperature: 0.2`, `max_tokens: endpoint.max_tokens`, and `messages: [system, user]`.
- Injects `"chat_template_kwargs": { "enable_thinking": endpoint.enable_thinking }` for `LocalObliterated` and `NvidiaNim`.
- Extracts `choices[0].message.content` with fallback to `choices[0].message.reasoning_content` (trimmed, non-empty).

---

## 6. 4-Stage Multi-Agent Pipeline & Stealth Distillation (`src/trading_agents.rs`)

### 6.1 Pipeline Stages (`run_native_agents_inner`)
1. **Context Hydration:** Normalizes `ticker = to_us_ticker(symbol)` and `qfex_sym = to_qfex_symbol(symbol)`. Fetches up to **5** Yahoo Finance RSS headlines (`fetch_yahoo_headlines(&ticker, 5)` — headlines only, never price/candle data) and loads up to **2** deduplicated, anti-contaminated lessons from `local_reasoning_adapter.jsonl`.
2. **Stage 1 — Technical Analyst:** Evaluates strictly against the active interval and `EntryMode`/`ExitMode` in `fresh_context` (plain ASCII, no LaTeX).
3. **Stage 2 — Bull & Bear Researchers:** Produce 3-bullet upside continuation vs. false-breakout/stop-loss risk cases from `technical` + `fresh_context`.
4. **Stage 3 — Risk Manager:** Evaluates SL, TP, and trailing stop risk under QFEX `24x7` `1.0x` zero-leverage and `10 bps` taker-fee constraints, incorporating `lessons_block`.
5. **Stage 4 — Portfolio Manager:** Outputs `BUY`, `SELL`, or `HOLD` on the first word + a 2-sentence plain-ASCII rationale, sanitized via `sanitize_plain_text` and persisted to `agent_memory.json` (rolling cap of `50` entries).

### 6.2 AI Parameter Seeding & Stealth Observer
- **AI Parameter Seeding (`trigger_ai_param_seeds_if_stale`):** Non-blocking background thread (max 2 in-flight, skipped under `cfg!(test)`) that feeds `JepaForecast`, last 8 bars, baseline stats, `agent_memory.json`, and 2 adapter lessons to the LLM, parses fenced/raw JSON via `parse_ai_param_seeds_json` (up to `12` items, clamped via `clamp_strategy_params`), and writes `strategies/<SYMBOL_SLUG>/ai_opti_seeds.json`.
- **Stealth Distillation Observer (`spawn_stealth_observer`):** Detached background thread (`apply_cooling_qos()`) using `TRADING_AGENT_LOCAL_URL` / `TRADING_AGENT_LOCAL_MODEL` (or `AgentLlmConfig::default()`) to distill `{ ticker, technical, risk_review, decision }` into a 1-sentence plain-ASCII `distilled_pattern` appended to `local_reasoning_adapter.jsonl`.
- **Anti-Contamination Filter (`load_adapter_lessons`):** Rejects any distilled line containing `"Raw decision:"`, `"structural gate"`, or `"strictly mandates"`, strips LaTeX via `sanitize_plain_text`, and deduplicates per normalized ticker.

---

## 7. Examples & Configuration Patterns

- **[`examples/jepa_and_hydra_routing.rs`](examples/jepa_and_hydra_routing.rs)** *(100% offline)*: Builds a 20-bar synthetic uptrend-to-drop series, runs `evaluate_jepa` and `evaluate_jepa_causal_mask`, prints calm vs. high-surprise `HydraRouter::route_chain` + `select_nvidia_model` tiers, and simulates a 2-failure circuit-breaker trip and 121s cooldown recovery.
- **[`examples/multi_agent_pipeline.rs`](examples/multi_agent_pipeline.rs)** *(live/hybrid)*: Runs `HydraRouter::chat_completion`, demonstrates `parse_ai_param_seeds_json` clamping on fenced JSON, and runs `run_native_agents_with_dir` when `NVIDIA_API_KEY` or `TRADING_AGENT_BASE_URL` is configured.
- **[`hydra_config.example.json`](hydra_config.example.json)**: Full JSON configuration matching `HydraConfig::default()`, loadable via `HydraConfig::from_json_file(path)`.

---

## 8. Operational Runbook, Diagnostics & Verification

```sh
# 1. Format, clippy lint, and deterministic offline unit tests
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# 2. Offline 8-D JEPA + Hydra routing + circuit-breaker simulation
cargo run --example jepa_and_hydra_routing

# 3. Live Hydra chat completion + AI seed parsing + 4-stage pipeline
cargo run --example multi_agent_pipeline

# 4. Live end-to-end smoke test (requires NVIDIA_API_KEY or Keychain + internet for Yahoo RSS)
cargo test -- --ignored live_native_agents_smoke_test

# 5. Inspect macOS Keychain NVIDIA_API_KEY & local gateway health
security find-generic-password -s "NVIDIA_API_KEY" -w >/dev/null && echo "Keychain OK"
curl -s http://127.0.0.1:8080/v1/models | head -c 300
```

---

## 9. Function-by-Function Annotated Reference

# Chapter 1: `src/lib.rs` — Core Primitives, Symbol Normalizers & Keychain

### 1.1 Domain Structs & Symbol Helpers (`src/lib.rs`)
- **What it is:** Crate root exporting `Bar`, `EntryMode`, `ExitMode`, `StrategyParams`, symbol normalizers (`to_qfex_symbol`, `from_qfex_symbol`, `symbol_slug`), `apply_cooling_qos`, and `read_nvidia_api_key`.
- **How it works:**
  1. `Bar::new` constructs copyable OHLCV bars; `EntryMode` / `ExitMode` / `StrategyParams` define the DRBT-Grid parameter schema (`snake_case` serde).
  2. `to_qfex_symbol` / `from_qfex_symbol` normalize between `"NVDA"`, `"US.NVDA"`, `"NVDA US Equity"`, and `"NVDA-USD"`. `symbol_slug` uppercases ASCII alphanumerics and maps all other characters to `'_'`.
  3. `read_nvidia_api_key` checks `NVIDIA_API_KEY` in the environment and falls back on macOS to `security find-generic-password -s <service> -w` across `NVIDIA_API_KEY`, `nvidia-api-key`, and `multi-model-ai-gateway`.
- **How it ties in:** Shared across `jepa.rs`, `hydra.rs`, and `trading_agents.rs` so symbol keys, parameter bounds, and Keychain credentials stay identical everywhere.

---

# Chapter 2: `src/jepa.rs` — Self-Supervised 8-D JEPA World Model

### 2.1 `dct_rhythm` & `encode_bar` (`src/jepa.rs`)
- **What it is:** Private feature-extraction primitives mapping raw OHLCV bars into $z_t \in [-1, 1]^8$.
- **How it works:** `dct_rhythm` computes the $\tanh$-scaled 1st and 2nd orthonormal DCT-II coefficients over up to 10 recent log returns; `encode_bar` combines `tanh`-squashed return, range, body, upper/lower wicks, centered volume ratio, and the 2 DCT coefficients.
- **How it ties in:** Called by `compute_latents` (batch/incremental evaluation) and `evaluate_jepa_causal_mask` (online causal pass).

### 2.2 `evaluate_jepa`, `evaluate_jepa_with_dir` & `step_jepa_online` (`src/jepa.rs`)
- **What it is:** Online linear latent predictor $z_{t+1} \approx W z_t$ (`JepaForecast`) with incremental `jepa_weights.json` persistence.
- **How it works:** Loads `(W, last_trained_ts)` for `to_qfex_symbol(symbol)` (or initializes $W = 0.5 \cdot I_8$). Iterates transitions, updating $W$ only when `bars[t + 2].ts > last_trained_ts` using $\eta = 0.05$, $\lambda = 10^{-4}$, $0.5 \cdot I_8$ anchor, and `[-2.0, 2.0]` clamping. Computes `surprise_p90`, checks VICReg collapse ($\text{Var}(\hat{y}_0) < 10^{-8}$), classifies `"BULLISH"` (`> 0.002`) / `"BEARISH"` (`< -0.002`) / `"NEUTRAL"`, and saves updated weights.
- **How it ties in:** Produces `JepaForecast` for `HydraRouter::route_chain`, `HydraRouter::select_nvidia_model`, and `trigger_ai_param_seeds_if_stale`.

### 2.3 `evaluate_jepa_causal_mask` (`src/jepa.rs`)
- **What it is:** $O(N)$ strictly causal per-bar entry filter (`Vec<bool>`) for backtest parity.
- **How it works:** Maintains causal prefix volume and updates $W$ strictly from transitions $\le k - 1$ before scoring bar $k$ (`k >= 5`), returning `false` only when uncollapsed `next_pred_0 < -0.002` (`BEARISH`).
- **How it ties in:** Guarantees walk-forward backtests match live JEPA entry vetoes without future-bar leakage.

---

# Chapter 3: `src/hydra.rs` — Hydra Auto-Router & Circuit Breaker

### 3.1 `HydraConfig` & `HydraConfig::from_json_file` (`src/hydra.rs`)
- **What it is:** 5-provider routing configuration (`ProviderEndpoint` list, NVIDIA NIM Fast/Balanced/Hard models, `circuit_breaker_cooldown_secs: 120`, `max_consecutive_failures: 2`, `prefer_local_on_low_surprise: true`).
- **How it works:** `Default` reads all provider URLs/models and `HYDRA_PREFER_LOCAL` from env; `from_json_file` deserializes JSON configs such as `hydra_config.example.json`.
- **How it ties in:** Passed to `HydraRouter::new(config)` at startup.

### 3.2 `HydraRouter` Health, Escalation & Tiering (`src/hydra.rs`)
- **What it is:** Stateful failover controller (`is_healthy`, `record_success`, `record_failure`, `is_high_conviction_regime`, `select_nvidia_model`, `route_chain`).
- **How it works:** Filters enabled/healthy endpoints, escalates remote providers (`NvidiaNim` -> `Gemini` -> `AgyDelegation`) ahead of local models when `is_high_conviction_regime` is true or `prefer_local_on_low_surprise` is false, and selects `nvidia_fast_model` / `nvidia_balanced_model` / `nvidia_hard_model` from `JepaForecast`.
- **How it ties in:** Drives `HydraRouter::chat_completion` failover order and model selection.

### 3.3 `HydraRouter::chat_completion` (`src/hydra.rs`)
- **What it is:** Synchronous OpenAI-compatible HTTP executor across `route_chain`.
- **How it works:** Resolves bearer keys (skipping `NvidiaNim`/`Gemini` when unconfigured), normalizes URLs (`/openai/chat/completions` for `Gemini`), injects `chat_template_kwargs: { enable_thinking }` for `LocalObliterated` and `NvidiaNim`, reads `content` or `reasoning_content`, and updates `ProviderHealth` on every outcome.
- **How it ties in:** Invoked directly or via `run_native_agents_with_hydra` in `src/trading_agents.rs`.

---

# Chapter 4: `src/trading_agents.rs` — 4-Stage Pipeline & Stealth Observer

### 4.1 Symbol, News & Memory Utilities (`src/trading_agents.rs`)
- **What it is:** `to_us_ticker`, `fetch_yahoo_headlines`, `sanitize_plain_text`, `load_agent_memory`, `save_agent_memory`, `parse_agent_stance`, and `latest_agent_decision`.
- **How it works:** Fetches up to `max_items` Yahoo RSS `<title>` entries, strips LaTeX (`\text{`, `\%`, `\sim`, `$`, `{`, `}`), stores ticker-normalized `AgentMemoryEntry` records in `agent_memory.json` (capped at 50), and parses `AgentStance` (`Buy` / `Sell` / `Hold`) within `max_age_secs`.
- **How it ties in:** Supplies clean context and cached AI stances to `run_native_agents_inner` and external trading loops.

### 4.2 AI Seed Synthesis (`src/trading_agents.rs`)
- **What it is:** `load_cached_ai_param_seeds`, `parse_ai_param_seeds_json`, and `trigger_ai_param_seeds_if_stale`.
- **How it works:** Checks TTL-cached `strategies/<SYMBOL_SLUG>/ai_opti_seeds.json`; if stale (and not `cfg!(test)`), spawns a max-2-inflight background thread (`SEED_INFLIGHT`) that prompts the LLM with `JepaForecast`, last 8 bars, and adapter lessons, then parses and clamps up to 12 `StrategyParams` proposals.
- **How it ties in:** Feeds regime-tailored parameter seeds into DRBT-Grid walk-forward optimizers.

### 4.3 4-Stage Pipeline & Stealth Observer (`src/trading_agents.rs`)
- **What it is:** `run_native_agents`, `run_native_agents_with_dir`, `run_native_agents_with_hydra`, `trigger_background_agent_if_stale`, `load_adapter_lessons`, and `spawn_stealth_observer`.
- **How it works:** `run_native_agents_inner` executes `Technical Analyst` -> `Bull & Bear Researchers` -> `Risk Manager` -> `Portfolio Manager`, persists `agent_memory.json`, and spawns `spawn_stealth_observer` (E-core QoS) to append a 1-sentence plain-ASCII `distilled_pattern` to `local_reasoning_adapter.jsonl` while `load_adapter_lessons` filters out contaminated patterns.
- **How it ties in:** Bridges `HydraRouter` + `JepaForecast` into actionable `BUY`/`SELL`/`HOLD` `AgentReport`s and continuous local distillation.
