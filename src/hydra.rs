use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::jepa::JepaForecast;

/// Supported LLM / agent execution backends in the Hydra Auto-Router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Local MLX / OpenAI-compatible obliterated model (`http://127.0.0.1:8080/v1`).
    LocalObliterated,
    /// Apple Intelligence (`apple-ai-bridge`).
    AppleAi,
    /// NVIDIA NIM free-tier / API inference endpoint.
    NvidiaNim,
    /// Google Gemini API endpoint.
    Gemini,
    /// Antigravity (AGY) multi-agent delegation (`antigravity-bridge`).
    AgyDelegation,
}

/// Per-provider endpoint & model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderEndpoint {
    pub kind: ProviderKind,
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub max_tokens: u32,
    pub enable_thinking: bool,
    pub priority: u8,
}

/// Top-level Hydra Auto-Router configuration (exact replica of multi-model-ai-gateway + JEPA + AGY).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HydraConfig {
    pub endpoints: Vec<ProviderEndpoint>,
    pub nvidia_fast_model: String,
    pub nvidia_balanced_model: String,
    pub nvidia_hard_model: String,
    pub circuit_breaker_cooldown_secs: u64,
    pub max_consecutive_failures: u32,
    pub prefer_local_on_low_surprise: bool,
}

impl Default for HydraConfig {
    fn default() -> Self {
        Self {
            endpoints: vec![
                ProviderEndpoint {
                    kind: ProviderKind::LocalObliterated,
                    enabled: true,
                    base_url: std::env::var("LOCAL_LLM_URL")
                        .unwrap_or_else(|_| "http://127.0.0.1:8080/v1".to_string()),
                    model: std::env::var("LOCAL_LLM_MODEL")
                        .unwrap_or_else(|_| "local-model".to_string()),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 1,
                },
                ProviderEndpoint {
                    kind: ProviderKind::AppleAi,
                    enabled: true,
                    base_url: "http://127.0.0.1:8080/v1".to_string(),
                    model: "apple-ai".to_string(),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 2,
                },
                ProviderEndpoint {
                    kind: ProviderKind::NvidiaNim,
                    enabled: true,
                    base_url: "https://integrate.api.nvidia.com/v1".to_string(),
                    model: std::env::var("NVIDIA_MODEL")
                        .unwrap_or_else(|_| "nvidia/nemotron-3.5-lightning-30b-a3b".to_string()),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 3,
                },
                ProviderEndpoint {
                    kind: ProviderKind::Gemini,
                    enabled: true,
                    base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
                    model: "gemini-2.5-flash".to_string(),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 4,
                },
                ProviderEndpoint {
                    kind: ProviderKind::AgyDelegation,
                    enabled: true,
                    base_url: "http://127.0.0.1:8787/agy".to_string(),
                    model: "agy-coordinator".to_string(),
                    max_tokens: 512,
                    enable_thinking: false,
                    priority: 5,
                },
            ],
            nvidia_fast_model: "nvidia/nemotron-3.5-bolt-e4b".to_string(),
            nvidia_balanced_model: "nvidia/nemotron-3.5-lightning-30b-a3b".to_string(),
            nvidia_hard_model: "nvidia/nemotron-3.5-super-vl-120b-a12b".to_string(),
            circuit_breaker_cooldown_secs: 120,
            max_consecutive_failures: 2,
            prefer_local_on_low_surprise: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ProviderHealth {
    consecutive_failures: u32,
    tripped_until: Option<Instant>,
}

/// JEPA-aware Hydra Auto-Router with circuit-breaker failover across Local, NVIDIA NIM, Gemini, and AGY.
#[derive(Debug, Clone)]
pub struct HydraRouter {
    pub config: HydraConfig,
    health: HashMap<ProviderKind, ProviderHealth>,
}

impl HydraRouter {
    pub fn new(config: HydraConfig) -> Self {
        Self {
            config,
            health: HashMap::new(),
        }
    }

    pub fn is_healthy(&self, kind: ProviderKind, now: Instant) -> bool {
        self.health
            .get(&kind)
            .and_then(|h| h.tripped_until)
            .is_none_or(|until| now >= until)
    }

    pub fn record_success(&mut self, kind: ProviderKind) {
        self.health.insert(
            kind,
            ProviderHealth {
                consecutive_failures: 0,
                tripped_until: None,
            },
        );
    }

    pub fn record_failure(&mut self, kind: ProviderKind, now: Instant) {
        let entry = self.health.entry(kind).or_default();
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if entry.consecutive_failures >= self.config.max_consecutive_failures {
            entry.tripped_until =
                Some(now + Duration::from_secs(self.config.circuit_breaker_cooldown_secs));
        }
    }

    /// Selects the ordered failover chain of healthy, enabled endpoints.
    /// When JEPA signals high surprise (>= 0.65) or high-confidence regime shift,
    /// escalates stronger remote/AGY backends ahead of local obliterated models.
    pub fn route_chain(&self, jepa: Option<&JepaForecast>, now: Instant) -> Vec<ProviderEndpoint> {
        let mut candidates: Vec<ProviderEndpoint> = self
            .config
            .endpoints
            .iter()
            .filter(|e| e.enabled && self.is_healthy(e.kind, now))
            .cloned()
            .collect();

        let high_conviction_regime =
            jepa.is_some_and(|j| j.confidence >= 0.70 || j.regime_surprise >= j.surprise_p90);

        candidates.sort_by_key(|e| {
            if high_conviction_regime && !self.config.prefer_local_on_low_surprise {
                match e.kind {
                    ProviderKind::NvidiaNim => 0,
                    ProviderKind::Gemini => 1,
                    ProviderKind::AgyDelegation => 2,
                    ProviderKind::AppleAi => 3,
                    ProviderKind::LocalObliterated => 4,
                }
            } else if high_conviction_regime && e.kind == ProviderKind::AgyDelegation {
                1
            } else {
                e.priority
            }
        });
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydra_routes_by_priority_and_trips_circuit_breaker() {
        let mut router = HydraRouter::new(HydraConfig::default());
        let now = Instant::now();
        let chain = router.route_chain(None, now);
        assert_eq!(chain[0].kind, ProviderKind::LocalObliterated);
        assert_eq!(chain[1].kind, ProviderKind::AppleAi);
        assert_eq!(chain[2].kind, ProviderKind::NvidiaNim);
        assert_eq!(chain[3].kind, ProviderKind::Gemini);
        assert_eq!(chain[4].kind, ProviderKind::AgyDelegation);

        // Trip LocalObliterated after 2 consecutive failures
        router.record_failure(ProviderKind::LocalObliterated, now);
        router.record_failure(ProviderKind::LocalObliterated, now);
        let failover = router.route_chain(None, now);
        assert_eq!(failover[0].kind, ProviderKind::AppleAi);
        assert!(
            !failover
                .iter()
                .any(|e| e.kind == ProviderKind::LocalObliterated)
        );

        // Recovers after cooldown
        let after = now + Duration::from_secs(121);
        let recovered = router.route_chain(None, after);
        assert_eq!(recovered[0].kind, ProviderKind::LocalObliterated);
    }

    #[test]
    fn hydra_config_round_trips_json() {
        let cfg = HydraConfig::default();
        let json = serde_json::to_string_pretty(&cfg).unwrap();
        let parsed: HydraConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.endpoints.len(), 5);
    }
}
