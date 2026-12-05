// SPDX-License-Identifier: MIT OR Apache-2.0
//! # tpt-nova-sim
//!
//! Simulation domain extension for tpt-nova: deterministic time, synthetic sensors, replay,
//! AI/RL environment primitives, and real-world dataset binding.
//!
//! Each subsystem is a separate crate re-exported here behind a feature of the same name
//! (`sensors`, `replay`, `agents`, `datasets`). `time` is always available.
//!
//! ```no_run
//! use std::time::Duration;
//! use tpt_nova_sim::time::{SimTime, sim_time_step_system};
//!
//! let mut sim = SimTime::new(Duration::from_millis(10)).unwrap(); // 100 Hz
//! sim_time_step_system(&mut sim, 1);
//! assert_eq!(sim.current_tick, 1);
//! ```

/// Deterministic time management (always enabled).
pub use tpt_nova_sim_time as time;

/// Synthetic LiDAR, camera, and IMU sensor models.
#[cfg(feature = "sensors")]
pub use tpt_nova_sim_sensors as sensors;

/// Deterministic event logging, storage, and playback.
#[cfg(feature = "replay")]
pub use tpt_nova_sim_replay as replay;

/// AI training and multi-agent coordination primitives.
#[cfg(feature = "agents")]
pub use tpt_nova_sim_agents as agents;

/// Real-world time-series ingestion and data binding.
#[cfg(feature = "datasets")]
pub use tpt_nova_sim_datasets as datasets;

/// Asset importers: URDF, point clouds, sensor calibration.
#[cfg(feature = "importers")]
pub use tpt_nova_sim_importers as importers;

/// Commonly used items from every enabled subsystem.
pub mod prelude {
    #[cfg(feature = "agents")]
    pub use crate::agents::{Env, PolicySlot, RandomPolicy, RlAgent, run_episode};
    #[cfg(feature = "datasets")]
    pub use crate::datasets::{
        CsvReader, DataBinding, DatasetStream, SyncPlayer, TimeSeriesSource,
    };
    #[cfg(feature = "replay")]
    pub use crate::replay::{LogReader, ReplayPlayer, ReplayRecorder};
    #[cfg(feature = "sensors")]
    pub use crate::sensors::{
        CameraSensor, CpuRaycastDriver, ImuSensor, LidarSensor, Primitive, Scene,
    };
    pub use crate::time::{
        AdaptiveStep, FixedStep, RateClock, SimRng, SimTime, TimeStepDriver, VariableStep,
    };
}
