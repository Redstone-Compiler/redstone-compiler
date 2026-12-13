//! Direct search over `Spec` worlds with Lean-checkable certificates.
//!
//! [`search`] generates candidate layouts from the truth table and runs an
//! independent branch-and-bound tree. A witness alone only gives an upper
//! bound. Replay the emitted certificate with `anytime-check` to certify the
//! interval. See `docs/spec_search.md` and `cargo spec-search`.
//!
//! This module and its tests build without the SAT backend. Comparisons
//! that invoke a solver live on the other side of the feature boundary.

pub use config::{Profile, SearchConfig};
pub use search::{search, search_certified, search_with_config, SearchResult};

use super::shared::{block_bound, class_bound, encode, netlist, verify};
pub use super::shared::{
    CellKind, ExactLayout, InputPolicy, Net, NetDriver, NetId, NorNetlist, OutputPolicy, Timing,
};

mod anytime;
mod config;
pub(super) mod geo_bound;
mod geo_floor;
mod joint;
pub(super) mod s3_sem;
mod s4_comp;
mod search;
mod survivor_embed;
pub mod tiles;
pub mod word;

// Research drivers. The mixed library builder in the SAT backend can
// consume S2 certificates in tests. No reverse imports are allowed.
#[cfg(test)]
mod experiment;
#[cfg(test)]
mod fast_opt_s0;
#[cfg(test)]
mod fast_opt_s1;
#[cfg(test)]
pub(super) mod fast_opt_s2;
#[cfg(test)]
mod fast_opt_status;
#[cfg(test)]
mod geo_cert;
#[cfg(test)]
mod merged_xor14;
#[cfg(test)]
mod real_lns;
#[cfg(test)]
mod s3_bin;
#[cfg(test)]
mod s5_bin;
#[cfg(test)]
mod s5_exact;
