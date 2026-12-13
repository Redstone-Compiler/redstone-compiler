//! Solver-independent representations and physical checks shared by both placers.
//! This layer cannot call either engine. Backend-specific adapters belong in the caller.

pub(super) mod block_bound;
pub(super) mod class_bound;
pub(super) mod encode;
pub(super) mod layout;
pub(super) mod netlist;
pub(super) mod timing;
pub(super) mod verify;

pub use encode::CellKind;
pub use layout::{ExactLayout, InputPolicy, OutputPolicy};
pub use netlist::{Net, NetDriver, NetId, NorNetlist};
pub use timing::{
    analyze as analyze_timing, analyze_from as analyze_timing_from, depth_bounds, Timing,
};
pub use verify::ExactVerificationFailure;
