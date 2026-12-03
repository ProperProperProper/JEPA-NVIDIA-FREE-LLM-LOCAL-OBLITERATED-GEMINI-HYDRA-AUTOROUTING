//! Live demonstration of Hydra Auto-Router chat completion + the 4-stage Trading Agents pipeline.
//!
//! Configure at least one backend before running (see `.env.example`):
//!   - Local gateway: `export LOCAL_LLM_URL=http://127.0.0.1:8080/v1`
//!   - NVIDIA NIM:    `export NVIDIA_API_KEY=nvapi-...` (or macOS Keychain)
//!   - Google Gemini: `export GEMINI_API_KEY=...`
//!
//! Run with:
//!   cargo run --example multi_agent_pipeline

use jepa_hydra_router::Bar;
use jepa_hydra_router::hydra::{HydraConfig, HydraRouter};
use jepa_hydra_router::jepa::evaluate_jepa;
use jepa_hydra_router::trading_agents::{
    AgentLlmConfig, parse_agent_stance, parse_ai_param_seeds_json, run_native_agents_with_dir,
};

fn main() {
    // 1. Compute a JEPA forecast from sample bars.
    let bars: Vec<Bar> = (0..12)
        .map(|i| {
            let p = 130.0 + i as f64 * 0.8;
            Bar::new(
                1_700_000_000 + i * 300,
                p - 0.3,
                p + 0.7,
                p - 0.5,
                p,
                1_500.0,
            )
        })
        .collect();
    let jepa = evaluate_jepa(&bars);

    // 2. Test HydraRouter::chat_completion failover across enabled endpoints.
    let mut router = HydraRouter::new(HydraConfig::default());
    println!("=== 1. Hydra Auto-Router Chat Completion ===");
    match router.chat_completion(
        "You are a concise quantitative assistant. Reply in 1 plain-ASCII sentence.",
        "Summarize what a bullish JEPA latent forecast with low surprise implies for grid entries.",
        jepa.as_ref(),
    ) {
        Ok(resp) => {
            println!("Provider: {:?} | Model: {}", resp.provider, resp.model);
            println!("Response: {}\n", resp.content);
        }
        Err(err) => {
            println!(
                "Hydra chat_completion skipped/failed (no live backend configured):\n  {err}\n"
            );
        }
    }

    // 3. Demonstrate bounded StrategyParams JSON parsing (used by AI optimizer seeding).
    let sample_ai_json = r#"```json
    [
      {
        "grid_lookback": 24,
        "grid_intervals": 5,
        "entry_mode": "upper_half_cross",
        "exit_mode": "any_grid_cross_down",
        "stop_loss_pct": 0.025,
        "take_profit_pct": 0.045,
        "trailing_activation_pct": 0.015,
        "trailing_stop_pct": 0.01
      }
    ]
    ```"#;
    let parsed_seeds = parse_ai_param_seeds_json(sample_ai_json);
    println!(
        "=== 2. Parsed AI StrategyParam Seeds ({} item) ===",
        parsed_seeds.len()
    );
    println!("{:#?}\n", parsed_seeds[0]);

    // 4. Run the 4-stage Trading Agents pipeline if an LLM backend is configured.
    let agent_cfg = AgentLlmConfig::default();
    let has_remote_key = agent_cfg.api_key.is_some();
    let has_explicit_url = std::env::var("TRADING_AGENT_BASE_URL").is_ok();

    println!("=== 3. 4-Stage Multi-Agent Pipeline ===");
    if !has_remote_key && !has_explicit_url {
        println!(
            "Skipping live 4-stage pipeline: set NVIDIA_API_KEY or TRADING_AGENT_BASE_URL to run."
        );
        return;
    }

    let jepa_line = jepa
        .as_ref()
        .map(|j| {
            format!(
                "JEPA: dir={}, score={:+.5}, surprise={:.4}, conf={:.0}%",
                j.direction,
                j.predicted_return_score,
                j.regime_surprise,
                j.confidence * 100.0
            )
        })
        .unwrap_or_else(|| "JEPA: unavailable".to_string());

    let context = format!(
        "Strategy: DRBT-Grid | Interval: 5m | lookback=24, intervals=5, SL=2.5%, TP=4.5%\n{jepa_line}"
    );
    let mem_dir = std::env::temp_dir().join("jepa_hydra_example_mem");
    match run_native_agents_with_dir("NVDA-USD", &context, &agent_cfg, Some(&mem_dir)) {
        Ok(report) => {
            let stance = parse_agent_stance(&report.decision);
            println!("Ticker: {} | Stance: {:?}", report.ticker, stance);
            println!("Decision: {}", report.decision);
        }
        Err(e) => {
            println!("4-stage pipeline failed: {e}");
        }
    }
}
