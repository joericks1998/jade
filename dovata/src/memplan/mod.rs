//! Author: Joe Ricks
//! File: src/memplan/mod.rs
//! Description: Declares the planner's parts and re-exports its main types.

pub mod address;
pub mod experts;
pub mod graph;
pub mod grow;
pub mod record;

pub use address::{place, place_with, AddressEntry, Backing, ExpertSplit, Experts, InstanceRegions, KvTiers, Piece, Placement, Plan, PlanError, PlanTensor, Region, Role, Source, Spill};
pub use experts::{ExpertPool, PoolLayer, MOST_EXPERTS};
pub use record::KvRecord;
pub use grow::{Extent, Grown, KV_RAM, KV_START, KV_VRAM, PIECE, STATES_START, VRAM_KEPT};
pub use graph::{plan, plan_graph, plan_graph_with, plan_to_fit, plan_to_fit_with, plan_with, trained_ctx, ContextBound, DEFAULT_CTX_MOST, Step, StepOp};
