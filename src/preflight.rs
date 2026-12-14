//! Public entry point for the host-only GGUF preflight. See
//! [`crate::model::preflight`] for the checks and why they run before CUDA
//! initialization.

pub use crate::model::preflight::{inspect, Report};

/// Opens `path` and runs the host-only checks. The mapping is dropped before
/// returning, so callers that then load the model pay a second header parse;
/// that is deliberate -- this is the fail-fast gate, not a cache.
pub fn inspect_path(
    path: impl AsRef<std::path::Path>,
) -> Result<Report, crate::error::ReflexError> {
    let file = crate::gguf::GgufFile::open(path)?;
    inspect(&file)
}
