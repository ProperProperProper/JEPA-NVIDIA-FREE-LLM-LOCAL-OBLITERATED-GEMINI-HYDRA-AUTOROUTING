use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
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

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.to_string())
}

impl Default for HydraConfig {
    fn default() -> Self {
        let prefer_local = std::env::var("HYDRA_PREFER_LOCAL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let nvidia_model = env_or("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b");

        Self {
            endpoints: vec![
                ProviderEndpoint {
                    kind: ProviderKind::LocalObliterated,
                    enabled: true,
                    base_url: env_or("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1"),
                    model: env_or("LOCAL_LLM_MODEL", "local-model"),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 1,
                },
                ProviderEndpoint {
                    kind: ProviderKind::AppleAi,
                    enabled: true,
                    base_url: env_or("APPLE_AI_URL", "http://127.0.0.1:8080/v1"),
                    model: env_or("APPLE_AI_MODEL", "apple-ai"),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 2,
                },
                ProviderEndpoint {
                    kind: ProviderKind::NvidiaNim,
                    enabled: true,
                    base_url: env_or("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                    model: nvidia_model.clone(),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 3,
                },
                ProviderEndpoint {
                    kind: ProviderKind::Gemini,
                    enabled: true,
                    base_url: env_or(
                        "GEMINI_BASE_URL",
                        "https://generativelanguage.googleapis.com/v1beta",
                    ),
                    model: env_or("GEMINI_MODEL", "gemini-2.5-flash"),
                    max_tokens: 256,
                    enable_thinking: false,
                    priority: 4,
                },
                ProviderEndpoint {
                    kind: ProviderKind::AgyDelegation,
                    enabled: true,
                    base_url: env_or("AGY_URL", "http://127.0.0.1:8787/agy"),
                    model: env_or("AGY_MODEL", "agy-coordinator"),
                    max_tokens: 512,
                    enable_thinking: false,
                    priority: 5,
                },
            ],
            nvidia_fast_model: env_or("NVIDIA_FAST_MODEL", "nvidia/nemotron-3.5-bolt-e4b"),
            nvidia_balanced_model: env_or("NVIDIA_BALANCED_MODEL", &nvidia_model),
            nvidia_hard_model: env_or(
                "NVIDIA_HARD_MODEL",
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
            ),
            circuit_breaker_cooldown_secs: 120,
            max_consecutive_failures: 2,
            prefer_local_on_low_surprise: prefer_local,
        }
    }
}

impl HydraConfig {
    /// Loads a [`HydraConfig`] from a JSON file (such as `hydra_config.example.json`).
    pub fn from_json_file(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read HydraConfig at {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid HydraConfig JSON in {}: {e}", path.display()))
    }
}

/// Successful response returned by [`HydraRouter::chat_completion`].
#[derive(Debug, Clone)]
pub struct HydraResponse {
    pub provider: ProviderKind,
    pub model: String,
    pub content: String,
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

    /// Returns `true` when JEPA indicates a high-surprise or high-confidence regime shift.
    pub fn is_high_conviction_regime(jepa: &JepaForecast) -> bool {
        jepa.confidence >= 0.70
            || jepa.regime_surprise >= 0.65
            || (jepa.surprise_p90 > 0.0 && jepa.regime_surprise >= jepa.surprise_p90)
    }

    /// Selects the NVIDIA NIM model tier (`fast` / `balanced` / `hard`) based on the JEPA regime.
    pub fn select_nvidia_model(&self, jepa: Option<&JepaForecast>) -> &str {
        let Some(j) = jepa else {
            return &self.config.nvidia_balanced_model;
        };
        if j.regime_surprise >= 0.65
            || (j.surprise_p90 > 0.0 && j.regime_surprise >= j.surprise_p90)
        {
            &self.config.nvidia_hard_model
        } else if j.regime_surprise < 0.25 && j.confidence < 0.50 {
            &self.config.nvidia_fast_model
        } else {
            &self.config.nvidia_balanced_model
        }
    }

    /// Selects the ordered failover chain of healthy, enabled endpoints.
    ///
    /// - Under normal / low-surprise regimes with `prefer_local_on_low_surprise = true`,
    ///   endpoints are ordered by `priority` (LocalObliterated -> AppleAi -> NvidiaNim -> Gemini -> AgyDelegation).
    /// - When JEPA signals high surprise (>= 0.65 or >= p90) or high-confidence regime shift (>= 0.70),
    ///   or when `prefer_local_on_low_surprise = false`, stronger remote/AGY backends are escalated
    ///   ahead of local obliterated models.
    pub fn route_chain(&self, jepa: Option<&JepaForecast>, now: Instant) -> Vec<ProviderEndpoint> {
        let mut candidates: Vec<ProviderEndpoint> = self
            .config
            .endpoints
            .iter()
            .filter(|e| e.enabled && self.is_healthy(e.kind, now))
            .cloned()
            .collect();

        let high_conviction_regime = jepa.is_some_and(Self::is_high_conviction_regime);
        let escalate_remote = high_conviction_regime || !self.config.prefer_local_on_low_surprise;

        candidates.sort_by_key(|e| {
            if escalate_remote {
                match e.kind {
                    ProviderKind::NvidiaNim => 0,
                    ProviderKind::Gemini => 1,
                    ProviderKind::AgyDelegation => 2,
                    ProviderKind::AppleAi => 3,
                    ProviderKind::LocalObliterated => 4,
                }
            } else {
                e.priority
            }
        });
        candidates
    }

    fn resolve_api_key(kind: ProviderKind) -> Option<String> {
        match kind {
            ProviderKind::NvidiaNim => crate::read_nvidia_api_key(),
            ProviderKind::Gemini => std::env::var("GEMINI_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            ProviderKind::LocalObliterated => std::env::var("LOCAL_LLM_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            ProviderKind::AppleAi => std::env::var("APPLE_AI_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            ProviderKind::AgyDelegation => std::env::var("AGY_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        }
    }

    fn completions_url(endpoint: &ProviderEndpoint) -> String {
        let base = endpoint.base_url.trim_end_matches('/');
        match endpoint.kind {
            ProviderKind::Gemini if !base.ends_with("/openai") => {
                format!("{base}/openai/chat/completions")
            }
            _ => format!("{base}/chat/completions"),
        }
    }

    /// Executes an OpenAI-compatible chat completion across the JEPA-routed failover chain,
    /// updating circuit-breaker health on success or failure.
    pub fn chat_completion(
        &mut self,
        system: &str,
        user: &str,
        jepa: Option<&JepaForecast>,
    ) -> Result<HydraResponse, String> {
        let chain = self.route_chain(jepa, Instant::now());
        if chain.is_empty() {
            return Err("No enabled/healthy Hydra endpoints available".to_string());
        }

        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(45))
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;

        let mut errors = Vec::new();
        for endpoint in chain {
            let api_key = Self::resolve_api_key(endpoint.kind);
            if matches!(
                endpoint.kind,
                ProviderKind::NvidiaNim | ProviderKind::Gemini
            ) && api_key.is_none()
            {
                errors.push(format!(
                    "{:?}: skipped (no API key configured)",
                    endpoint.kind
                ));
                continue;
            }

            let model = if endpoint.kind == ProviderKind::NvidiaNim {
                self.select_nvidia_model(jepa).to_string()
            } else {
                endpoint.model.clone()
            };

            let url = Self::completions_url(&endpoint);
            let mut body = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ],
                "temperature": 0.2,
                "max_tokens": endpoint.max_tokens
            });
            if matches!(
                endpoint.kind,
                ProviderKind::LocalObliterated | ProviderKind::NvidiaNim
            ) {
                body["chat_template_kwargs"] =
                    json!({ "enable_thinking": endpoint.enable_thinking });
            }

            let mut req = client.post(&url).json(&body);
            if let Some(key) = &api_key {
                req = req.bearer_auth(key);
            }

            match req.send() {
                Ok(resp) => {
                    let status = resp.status();
                    match resp.json::<Value>() {
                        Ok(v) if status.is_success() => {
                            if let Some(content) = v["choices"][0]["message"]["content"]
                                .as_str()
                                .or_else(|| {
                                    v["choices"][0]["message"]["reasoning_content"].as_str()
                                })
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                            {
                                self.record_success(endpoint.kind);
                                return Ok(HydraResponse {
                                    provider: endpoint.kind,
                                    model,
                                    content,
                                });
                            }
                            self.record_failure(endpoint.kind, Instant::now());
                            errors.push(format!(
                                "{:?}: empty choices[0].message.content",
                                endpoint.kind
                            ));
                        }
                        Ok(v) => {
                            self.record_failure(endpoint.kind, Instant::now());
                            errors.push(format!("{:?}: HTTP {status}: {v}", endpoint.kind));
                        }
                        Err(e) => {
                            self.record_failure(endpoint.kind, Instant::now());
                            errors
                                .push(format!("{:?}: invalid JSON ({status}): {e}", endpoint.kind));
                        }
                    }
                }
                Err(e) => {
                    self.record_failure(endpoint.kind, Instant::now());
                    errors.push(format!("{:?}: request failed ({url}): {e}", endpoint.kind));
                }
            }
        }

        Err(format!(
            "All Hydra providers failed: {}",
            errors.join(" | ")
        ))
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

    #[test]
    fn hydra_escalates_remote_on_high_jepa_surprise() {
        let router = HydraRouter::new(HydraConfig::default());
        let now = Instant::now();
        let high_surprise = JepaForecast {
            direction: "BEARISH",
            predicted_return_score: -0.015,
            regime_surprise: 0.72,
            surprise_p90: 0.50,
            confidence: 0.55,
        };
        let chain = router.route_chain(Some(&high_surprise), now);
        assert_eq!(chain[0].kind, ProviderKind::NvidiaNim);
        assert_eq!(chain[1].kind, ProviderKind::Gemini);
        assert_eq!(chain[2].kind, ProviderKind::AgyDelegation);
        assert_eq!(chain[3].kind, ProviderKind::AppleAi);
        assert_eq!(chain[4].kind, ProviderKind::LocalObliterated);
    }

    #[test]
    fn hydra_does_not_escalate_on_zero_surprise() {
        let router = HydraRouter::new(HydraConfig::default());
        let now = Instant::now();
        let flat = JepaForecast {
            direction: "NEUTRAL",
            predicted_return_score: 0.0,
            regime_surprise: 0.0,
            surprise_p90: 0.0,
            confidence: 0.05,
        };
        let chain = router.route_chain(Some(&flat), now);
        assert_eq!(chain[0].kind, ProviderKind::LocalObliterated);
    }

    #[test]
    fn hydra_respects_prefer_local_false() {
        let cfg = HydraConfig {
            prefer_local_on_low_surprise: false,
            ..Default::default()
        };
        let router = HydraRouter::new(cfg);
        let chain = router.route_chain(None, Instant::now());
        assert_eq!(chain[0].kind, ProviderKind::NvidiaNim);
    }

    #[test]
    fn hydra_selects_nvidia_model_tier_by_jepa_regime() {
        let router = HydraRouter::new(HydraConfig::default());
        assert_eq!(
            router.select_nvidia_model(None),
            router.config.nvidia_balanced_model
        );

        let calm = JepaForecast {
            direction: "NEUTRAL",
            predicted_return_score: 0.001,
            regime_surprise: 0.10,
            surprise_p90: 0.40,
            confidence: 0.40,
        };
        assert_eq!(
            router.select_nvidia_model(Some(&calm)),
            router.config.nvidia_fast_model
        );

        let shock = JepaForecast {
            direction: "BEARISH",
            predicted_return_score: -0.02,
            regime_surprise: 0.68,
            surprise_p90: 0.50,
            confidence: 0.80,
        };
        assert_eq!(
            router.select_nvidia_model(Some(&shock)),
            router.config.nvidia_hard_model
        );
    }

    #[test]
    fn hydra_record_success_resets_failure_count() {
        let mut router = HydraRouter::new(HydraConfig::default());
        let now = Instant::now();
        router.record_failure(ProviderKind::LocalObliterated, now);
        router.record_success(ProviderKind::LocalObliterated);
        // A single subsequent failure should not trip max_consecutive_failures=2
        router.record_failure(ProviderKind::LocalObliterated, now);
        assert!(router.is_healthy(ProviderKind::LocalObliterated, now));
    }

    #[test]
    fn hydra_config_loads_example_json_file() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("hydra_config.example.json");
        let cfg = HydraConfig::from_json_file(&path).expect("load hydra_config.example.json");
        assert_eq!(cfg.endpoints.len(), 5);
        assert_eq!(cfg.nvidia_fast_model, "nvidia/nemotron-3.5-bolt-e4b");
    }

    fn spawn_mock_server(
        responses: Vec<(&'static str, String)>,
    ) -> (
        String,
        std::sync::mpsc::Receiver<String>,
        std::thread::JoinHandle<()>,
    ) {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();

        let handle = std::thread::spawn(move || {
            for (status_line, body) in responses {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let _ = tx.send(req);
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        (format!("http://127.0.0.1:{}", addr.port()), rx, handle)
    }

    #[test]
    fn hydra_chat_completion_fails_over_and_trips_circuit_breaker() {
        let (fail_url, _fail_rx, fail_handle) = spawn_mock_server(vec![
            (
                "500 Internal Server Error",
                r#"{"error":"boom1"}"#.to_string(),
            ),
            (
                "500 Internal Server Error",
                r#"{"error":"boom2"}"#.to_string(),
            ),
        ]);
        let (ok_url, ok_rx, ok_handle) = spawn_mock_server(vec![
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"HOLD calm regime"}}]}"#.to_string(),
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"HOLD second call"}}]}"#.to_string(),
            ),
        ]);

        let cfg = HydraConfig {
            endpoints: vec![
                ProviderEndpoint {
                    kind: ProviderKind::LocalObliterated,
                    enabled: true,
                    base_url: format!("{fail_url}/v1"),
                    model: "local-test".to_string(),
                    max_tokens: 64,
                    enable_thinking: false,
                    priority: 1,
                },
                ProviderEndpoint {
                    kind: ProviderKind::AppleAi,
                    enabled: true,
                    base_url: format!("{ok_url}/v1"),
                    model: "apple-test".to_string(),
                    max_tokens: 64,
                    enable_thinking: false,
                    priority: 2,
                },
            ],
            max_consecutive_failures: 2,
            ..Default::default()
        };

        let mut router = HydraRouter::new(cfg);
        // Call 1: Local fails (1st failure), fails over to AppleAi
        let r1 = router
            .chat_completion("sys", "usr1", None)
            .expect("failover 1");
        assert_eq!(r1.provider, ProviderKind::AppleAi);
        assert_eq!(r1.content, "HOLD calm regime");
        assert!(router.is_healthy(ProviderKind::LocalObliterated, Instant::now()));

        // Call 2: Local fails (2nd failure -> trips circuit breaker), fails over to AppleAi
        let r2 = router
            .chat_completion("sys", "usr2", None)
            .expect("failover 2");
        assert_eq!(r2.provider, ProviderKind::AppleAi);
        assert_eq!(r2.content, "HOLD second call");
        assert!(!router.is_healthy(ProviderKind::LocalObliterated, Instant::now()));

        let req1 = ok_rx.recv().unwrap();
        assert!(req1.starts_with("POST /v1/chat/completions "));
        let _ = fail_handle.join();
        let _ = ok_handle.join();
    }

    #[test]
    fn hydra_gemini_url_and_reasoning_content_fallback() {
        let (gemini_url, rx, handle) = spawn_mock_server(vec![(
            "200 OK",
            r#"{"choices":[{"message":{"content":null,"reasoning_content":"BUY fallback reasoning"}}]}"#.to_string(),
        )]);

        let cfg = HydraConfig {
            endpoints: vec![ProviderEndpoint {
                kind: ProviderKind::Gemini,
                enabled: true,
                base_url: format!("{gemini_url}/v1beta"),
                model: "gemini-2.5-flash".to_string(),
                max_tokens: 128,
                enable_thinking: false,
                priority: 1,
            }],
            ..Default::default()
        };

        // Temporarily set GEMINI_API_KEY under a static lock
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap();
        let prev = std::env::var("GEMINI_API_KEY").ok();
        unsafe {
            std::env::set_var("GEMINI_API_KEY", "test-gemini-key");
        }
        let mut router = HydraRouter::new(cfg);
        let resp = router
            .chat_completion("sys", "usr", None)
            .expect("gemini ok");
        if let Some(v) = prev {
            unsafe { std::env::set_var("GEMINI_API_KEY", v) };
        } else {
            unsafe { std::env::remove_var("GEMINI_API_KEY") };
        }

        assert_eq!(resp.provider, ProviderKind::Gemini);
        assert_eq!(resp.content, "BUY fallback reasoning");
        let raw_req = rx.recv().unwrap();
        assert!(raw_req.starts_with("POST /v1beta/openai/chat/completions "));
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("authorization: bearer test-gemini-key")
        );
        let _ = handle.join();
    }
}
