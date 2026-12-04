//! Pure-Rust PTM site localization core library (`onsite-core`).
//!
//! Provides exact Rust implementations of:
//! - Peptide chemistry, embedded OpenMS/UniMod modification database, ProForma/OpenMS conversion
//! - OpenMS-compatible theoretical b/y fragment spectrum generation
//! - AScore, PhosphoRS, LucXor (LuciPHOr2), and decoy-amino-acid global FLR

pub mod ascore;
pub mod chemistry;
pub mod decoy_flr;
pub mod lucxor;
pub mod merge;
pub mod phosphors;
pub mod proforma;
pub mod psm;
pub mod spectrum;
pub mod stats;
