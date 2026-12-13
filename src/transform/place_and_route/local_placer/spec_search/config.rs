//! Reproducible presets for cold Spec synthesis. Research-only options live
//! under cfg(test), and never override these values.
use std::path::PathBuf;

use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    #[default]
    Default,
    Fast,
    Prove,
    Benchmark,
}

impl std::str::FromStr for Profile {
    type Err = eyre::Report;

    fn from_str(s: &str) -> eyre::Result<Self> {
        match s {
            "default" => Ok(Self::Default),
            "fast" => Ok(Self::Fast),
            "prove" => Ok(Self::Prove),
            "benchmark" => Ok(Self::Benchmark),
            _ => eyre::bail!("unknown profile {s}, expected default, fast, prove or benchmark"),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SearchConfig {
    pub profile: Profile,
    pub time_ms: u64,
    pub max_nodes: usize,
    /// Optional independent full-vocabulary proof, verified before pruning.
    pub geo_certificate: Option<PathBuf>,
}

impl SearchConfig {
    pub fn new(profile: Profile) -> Self {
        let (time_ms, max_nodes) = match profile {
            Profile::Default => (2_500, 50_000),
            Profile::Fast => (1_000, 1_000),
            Profile::Prove => (60_000, 250_000),
            Profile::Benchmark => (10_000, 1_000),
        };
        Self {
            profile,
            time_ms,
            max_nodes,
            geo_certificate: None,
        }
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self::new(Profile::default())
    }
}
