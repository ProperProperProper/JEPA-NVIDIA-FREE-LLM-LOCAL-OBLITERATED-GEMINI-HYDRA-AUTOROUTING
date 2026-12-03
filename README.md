# JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING

Standalone Rust crate for JEPA-guided multi-provider AI routing:

- **Self-Supervised 8-D JEPA (`src/jepa.rs`):** Latent market-state predictor using log returns, candle geometry, volume ratio, and 10-bar DCT-II frequency rhythm with elastic identity regularization, VICReg-style variance floor, and `jepa_weights.json` incremental persistence.
- **Hydra Auto-Router (`src/hydra.rs`):** Circuit-breaker failover & JEPA-regime-aware routing across:
  1. `LocalObliterated` (local OpenAI-compatible / Ollama / LM Studio)
  2. `NvidiaNim` (NVIDIA NIM free-tier / API)
  3. `Gemini` (Google Gemini API)
  4. `AgyDelegation` (Antigravity multi-agent delegation / MCP gateway)
- **4-Stage Analysis Pipeline (`src/trading_agents.rs`):** `Technical Analyst` → `Bull & Bear Researchers` → `Risk Manager` → `Portfolio Manager`, with `enable_thinking: false`, `max_tokens: 256`, ticker-isolated `agent_memory.json`, and stealth local distillation (`local_reasoning_adapter.jsonl`).

## Quick Check

```sh
cargo test
```
