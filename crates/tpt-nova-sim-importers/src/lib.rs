// SPDX-License-Identifier: MIT OR Apache-2.0
//! Asset importers for tpt-nova-sim (spec §7 and `vectis-domain.toml` `[assets]`).
//!
//! * [`urdf`]: robot kinematic trees from URDF (a self-contained XML subset parser).
//! * [`point_cloud`]: ASCII PLY and XYZ point clouds.
//! * [`calibration`]: camera intrinsics, distortion, and extrinsics.
//!
//! * [`rosbag`]: ROS 1 bag files (uncompressed, format 2.0).
//!
//! A strata importer is not implemented yet; see `TODO.md`.

pub mod calibration;
pub mod point_cloud;
pub mod rosbag;
pub mod urdf;
pub mod xml;

use std::fmt;

/// Errors from any importer.
#[derive(Debug)]
pub enum ImportError {
    Io(std::io::Error),
    /// Malformed input, with a human-readable location.
    Parse(String),
    /// Input is well-formed but semantically invalid (dangling reference, bad value, ...).
    Invalid(String),
    Unsupported(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImportError::Io(e) => write!(f, "import I/O error: {e}"),
            ImportError::Parse(m) => write!(f, "parse error: {m}"),
            ImportError::Invalid(m) => write!(f, "invalid asset: {m}"),
            ImportError::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for ImportError {}

impl From<std::io::Error> for ImportError {
    fn from(e: std::io::Error) -> Self {
        ImportError::Io(e)
    }
}

/// Parse `n` whitespace-separated numbers from `text`.
pub(crate) fn parse_numbers(text: &str, n: usize, what: &str) -> Result<Vec<f64>, ImportError> {
    let vals: Result<Vec<f64>, _> = text.split_whitespace().map(str::parse::<f64>).collect();
    let vals =
        vals.map_err(|_| ImportError::Parse(format!("{what}: '{text}' is not a list of numbers")))?;
    if vals.len() != n {
        return Err(ImportError::Parse(format!(
            "{what}: expected {n} numbers, got {}",
            vals.len()
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(ImportError::Invalid(format!(
            "{what}: values must be finite"
        )));
    }
    Ok(vals)
}
