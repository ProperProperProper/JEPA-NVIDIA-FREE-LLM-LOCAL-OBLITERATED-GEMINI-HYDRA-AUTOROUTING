use serde::{Deserialize, Serialize};

pub mod hydra;
pub mod jepa;
pub mod trading_agents;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bar {
    pub ts: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

impl Bar {
    pub fn new(ts: i64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
        Self {
            ts,
            open,
            high,
            low,
            close,
            volume,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EntryMode {
    #[default]
    AnyGridCross,
    TopBreakout,
    UpperHalfCross,
    LowerHalfCross,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExitMode {
    #[default]
    AnyGridCrossDown,
    TopBreakdown,
    BottomBreakdown,
    LowerHalfBreakdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyParams {
    pub grid_lookback: usize,
    pub grid_intervals: usize,
    pub entry_mode: EntryMode,
    pub exit_mode: ExitMode,
    pub stop_loss_pct: f64,
    pub take_profit_pct: f64,
    pub trailing_activation_pct: f64,
    pub trailing_stop_pct: f64,
}

impl Default for StrategyParams {
    fn default() -> Self {
        Self {
            grid_lookback: 45,
            grid_intervals: 4,
            entry_mode: EntryMode::AnyGridCross,
            exit_mode: ExitMode::AnyGridCrossDown,
            stop_loss_pct: 0.02,
            take_profit_pct: 0.03,
            trailing_activation_pct: 0.0,
            trailing_stop_pct: 0.0,
        }
    }
}

pub fn to_qfex_symbol(symbol: &str) -> String {
    let s = symbol.trim().to_ascii_uppercase();
    let base = s
        .strip_suffix(" US EQUITY")
        .or_else(|| s.strip_suffix(" EQUITY"))
        .unwrap_or(&s)
        .trim();
    if base.ends_with("-USD") {
        base.to_string()
    } else {
        format!("{base}-USD")
    }
}

pub fn from_qfex_symbol(symbol: &str) -> String {
    let s = symbol.trim().to_ascii_uppercase();
    let s = s.strip_prefix("US.").unwrap_or(&s);
    let s = s
        .strip_suffix(" US EQUITY")
        .or_else(|| s.strip_suffix(" EQUITY"))
        .unwrap_or(s)
        .trim();
    s.strip_suffix("-USD").unwrap_or(s).to_string()
}

pub fn symbol_slug(symbol: &str) -> String {
    symbol
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

pub fn apply_cooling_qos() {}
