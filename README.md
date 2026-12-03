# JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING

Standalone Rust crate for:
- **Self-Supervised 8-D JEPA (`src/jepa.rs`):** Latent market-state predictor using log returns, candle geometry, volume ratio, and 10-bar DCT-II frequency rhythm with elastic identity regularization and VICReg-style variance floor.
- **Hydra AI Auto-Router (`src/trading_agents.rs`):** 4-stage analysis pipeline (`Technical Analyst` → `Bull & Bear Researchers` → `Risk Manager` → `Portfolio Manager`) with multi-provider routing (NVIDIA NIM, local OpenAI-compatible/obliterated LLMs, Gemini), `enable_thinking: false`, `max_tokens: 256`, ticker-isolated memory, and stealth local reasoning distillation.

## Quick Check

```sh
cargo test
```
