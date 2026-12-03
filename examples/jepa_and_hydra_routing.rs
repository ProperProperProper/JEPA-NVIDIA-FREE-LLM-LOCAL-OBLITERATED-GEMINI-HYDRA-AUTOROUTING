//! Offline demonstration of 8-D JEPA latent forecasting, causal entry masking,
//! JEPA-regime-aware Hydra routing, NVIDIA model tiering, and circuit-breaker failover.
//!
//! Run with:
//!   cargo run --example jepa_and_hydra_routing

use jepa_hydra_router::Bar;
use jepa_hydra_router::hydra::{HydraConfig, HydraRouter, ProviderKind};
use jepa_hydra_router::jepa::{JepaForecast, evaluate_jepa, evaluate_jepa_causal_mask};
use std::time::{Duration, Instant};

fn main() {
    // 1. Construct a synthetic 20-bar market series (initial uptrend followed by a sharp drop).
    let mut bars = Vec::new();
    for i in 0..12 {
        let base = 100.0 + i as f64 * 1.2;
        bars.push(Bar::new(
            1_700_000_000 + i * 300,
            base - 0.4,
            base + 1.0,
            base - 0.8,
            base,
            1_200.0 + i as f64 * 50.0,
        ));
    }
    for i in 12..20 {
        let base = 114.0 - (i - 12) as f64 * 3.5;
        bars.push(Bar::new(
            1_700_000_000 + i * 300,
            base + 1.5,
            base + 2.0,
            base - 1.2,
            base,
            2_500.0 + i as f64 * 100.0,
        ));
    }

    // 2. Run 8-D JEPA online latent predictor.
    let forecast = evaluate_jepa(&bars).expect("need >= 6 bars for JEPA");
    println!("=== 8-D JEPA Forecast ===");
    println!(
        "direction={} score={:+.5} surprise={:.4} (p90={:.4}) confidence={:.1}%",
        forecast.direction,
        forecast.predicted_return_score,
        forecast.regime_surprise,
        forecast.surprise_p90,
        forecast.confidence * 100.0
    );

    // 3. Compute strictly causal per-bar entry filter mask for backtest parity.
    let causal_mask = evaluate_jepa_causal_mask(&bars);
    let vetoed: Vec<usize> = causal_mask
        .iter()
        .enumerate()
        .filter_map(|(idx, &allowed)| (!allowed).then_some(idx))
        .collect();
    println!("Causal JEPA vetoed bar indices (BEARISH): {vetoed:?}\n");

    // 4. Inspect Hydra Auto-Router failover chains under calm vs high-surprise regimes.
    let mut router = HydraRouter::new(HydraConfig::default());
    let now = Instant::now();

    let calm = JepaForecast {
        direction: "NEUTRAL",
        predicted_return_score: 0.001,
        regime_surprise: 0.12,
        surprise_p90: 0.45,
        confidence: 0.40,
    };
    println!("=== Hydra Chain (Calm Regime: prefer local) ===");
    for (i, ep) in router.route_chain(Some(&calm), now).iter().enumerate() {
        println!(
            "  #{}: {:?} -> {} (model: {})",
            i + 1,
            ep.kind,
            ep.base_url,
            ep.model
        );
    }
    println!(
        "  NVIDIA NIM tier selected: {}\n",
        router.select_nvidia_model(Some(&calm))
    );

    println!("=== Hydra Chain (High-Surprise / High-Conviction Regime: escalate remote) ===");
    for (i, ep) in router.route_chain(Some(&forecast), now).iter().enumerate() {
        println!(
            "  #{}: {:?} -> {} (model: {})",
            i + 1,
            ep.kind,
            ep.base_url,
            ep.model
        );
    }
    println!(
        "  NVIDIA NIM tier selected: {}\n",
        router.select_nvidia_model(Some(&forecast))
    );

    // 5. Simulate circuit-breaker tripping and cooldown recovery.
    println!("=== Circuit Breaker Simulation ===");
    router.record_failure(ProviderKind::LocalObliterated, now);
    router.record_failure(ProviderKind::LocalObliterated, now);
    let after_trip: Vec<ProviderKind> = router
        .route_chain(Some(&calm), now)
        .into_iter()
        .map(|e| e.kind)
        .collect();
    println!("After 2 failures on LocalObliterated: {after_trip:?}");

    let after_cooldown = now + Duration::from_secs(121);
    let recovered: Vec<ProviderKind> = router
        .route_chain(Some(&calm), after_cooldown)
        .into_iter()
        .map(|e| e.kind)
        .collect();
    println!("After 121s cooldown: {recovered:?}");
}
