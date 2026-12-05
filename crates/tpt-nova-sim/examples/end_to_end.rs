// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end example: a 1 kHz deterministic simulation with a LiDAR, a camera, and an IMU,
//! a 100 Hz RL agent, a replay recording, and a synchronized dataset playback.
//!
//! Run with: `cargo run -p tpt-nova-sim --example end_to_end`

use std::sync::Arc;
use std::time::Duration;

use tpt_nova_sim::agents::{
    Action, ActionSpec, Env, Observation, PolicyInferenceDriver, PolicySlot, RlAgent, Space, Step,
    run_episode,
};
use tpt_nova_sim::datasets::{CsvReader, DatasetReaderDriver, SyncPlayer};
use tpt_nova_sim::prelude::*;
use tpt_nova_sim::replay::{
    CompressionLevel, LogReader, OverwriteInjection, ReplayPlayer, ReplayRecorder,
    replay_playback_system,
};
use tpt_nova_sim::sensors::{
    ImageFormat, LidarSensor, PointCloud, SensorNoise, sensor_poll_system,
};
use tpt_nova_sim::time::sim_time_step_system;

const TICK_NS: u64 = 1_000_000; // 1 kHz
const TICKS: u64 = 2_000; // 2 s of simulated time

/// Ground truth: a sphere 20 m ahead of the vehicle.
fn scene() -> Scene {
    let mut s = Scene::new();
    s.add(Primitive::Sphere {
        center: [20.0, 0.0, 0.0],
        radius: 2.0,
        id: 42,
    });
    s.add(Primitive::Plane {
        normal: [0.0, 0.0, 1.0],
        offset: -1.0,
        id: 1,
    });
    s
}

/// 1-D position controller: observation is position, action is velocity.
struct Positioner {
    pos: f64,
    obs: Space,
    act: Space,
}

impl Env for Positioner {
    fn observation_space(&self) -> &Space {
        &self.obs
    }
    fn action_space(&self) -> &ActionSpec {
        &self.act
    }
    fn reset(&mut self, _seed: Option<u64>) -> Observation {
        self.pos = 5.0;
        vec![self.pos]
    }
    fn step(&mut self, action: &Action) -> Step {
        let Action::Continuous(v) = action else {
            unreachable!("continuous action space")
        };
        self.pos += 0.01 * v[0];
        Step {
            observation: vec![self.pos],
            reward: -self.pos.abs(),
            terminated: false,
            truncated: false,
        }
    }
}

/// Proportional controller toward the origin.
struct P;
impl PolicyInferenceDriver for P {
    fn infer(&mut self, obs: &[f64], _space: &ActionSpec) -> Action {
        Action::Continuous(vec![-obs[0]])
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scene = scene();
    let driver = CpuRaycastDriver::default();
    let mut rng = SimRng::new(2026);
    let mut sim = SimTime::new(Duration::from_nanos(TICK_NS))?;

    // Sensors, each sampled on its own rate derived from simulation ticks.
    let lidar_clock = RateClock::new(10, Duration::from_nanos(TICK_NS))?;
    let camera_clock = RateClock::new(30, Duration::from_nanos(TICK_NS))?;
    let imu_clock = RateClock::new(1000, Duration::from_nanos(TICK_NS))?;
    let mut lidar = LidarSensor {
        position: [0.0; 3],
        orientation: [0.0, 0.0, 0.0, 1.0],
        scan_rate_hz: 10.0,
        max_range: 100.0,
        angular_resolution: 0.005,
        elevation_channels: 8,
        vertical_fov: 0.4,
        noise_model: SensorNoise::Gaussian { stddev: 0.01 },
        last_scan: None,
    };
    let camera = CameraSensor {
        position: [0.0; 3],
        orientation: [
            0.0,
            -std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
        ],
        fov: 0.5,
        resolution: (64, 48),
        output_format: ImageFormat::Depth,
    };
    let mut imu = ImuSensor::new([0.0; 3], [0.0, 0.0, 0.0, 1.0]);
    imu.accel_noise = [0.01; 3];
    imu.drift_walk = [0.001; 3];

    // Record the run.
    let mut recorder = ReplayRecorder::new("run.nrec".into(), CompressionLevel::None);
    recorder.start(Vec::new(), TICK_NS, 2026)?;
    let mut scans = 0usize;
    let mut camera_frames = 0usize;
    let mut imu_samples = 0usize;
    let mut last_cloud: Option<PointCloud> = None;
    while sim.current_tick < TICKS {
        let tick = sim.current_tick;
        if sensor_poll_system(&lidar_clock, tick) {
            let cloud = lidar.scan(&scene, &driver, &mut rng, tick)?;
            // Record the cloud's point count as the sensor's observable state.
            recorder.observe(1, 0, &[cloud.points.len() as f64]);
            scans += 1;
            last_cloud = Some(cloud);
        }
        if sensor_poll_system(&camera_clock, tick) {
            let frame = camera.render(&scene, &driver)?;
            camera_frames += 1;
            recorder.observe(2, 0, &[f64::from(frame.data[frame.data.len() / 2])]);
        }
        if sensor_poll_system(&imu_clock, tick) {
            let r = imu.sample(&mut rng, [0.0, 0.0, 9.81], [0.0; 3], TICK_NS as f64 * 1e-9);
            imu_samples += 1;
            recorder.observe(3, 0, &r.accel);
        }
        recorder.record_tick(tick)?;
        sim_time_step_system(&mut sim, 1);
    }
    let bytes = recorder.finish()?;
    println!(
        "sim: {TICKS} ticks; {scans} lidar scans, {camera_frames} camera frames, {imu_samples} IMU samples"
    );
    if let Some(c) = &last_cloud {
        println!(
            "last cloud: {} points; first point {:?}",
            c.points.len(),
            c.points.first()
        );
    }

    // Replay the recording and scrub to the middle.
    let log = Arc::new(LogReader::from_bytes(&bytes)?);
    let mut player = ReplayPlayer::new(Arc::clone(&log));
    player.play();
    let played = replay_playback_system(&mut player, TICKS, &mut OverwriteInjection)?;
    println!(
        "replay: {played} frames played back, {} bytes logged",
        bytes.len()
    );
    player.seek(TICKS / 2)?;
    println!(
        "scrubbed to tick {} (IMU accel_x = {:.5})",
        TICKS / 2,
        player.world()[&(3, 0)][0]
    );

    // Agent at a fixed 100 Hz decision rate.
    let mut env = Positioner {
        pos: 0.0,
        obs: Space::boxed(vec![-100.0], vec![100.0])?,
        act: Space::boxed(vec![-10.0], vec![10.0])?,
    };
    let mut agent = RlAgent::new("p-controller", env.obs.clone(), env.act.clone());
    let mut policy = PolicySlot::new("p-controller", Box::new(P));
    let clock = RateClock::new(100, Duration::from_nanos(TICK_NS))?;
    let mut agent_sim = SimTime::new(Duration::from_nanos(TICK_NS))?;
    let stats = run_episode(
        &mut env,
        &mut agent,
        &mut policy,
        &clock,
        &mut agent_sim,
        1_000,
        Some(0),
    )?;
    println!(
        "agent: {} decisions, final position {:.4}, total reward {:.2}",
        stats.decisions, env.pos, stats.total_reward
    );

    // Synchronized playback of two recorded streams.
    let imu_csv = "t,ax\n0.00,0.0\n0.01,0.1\n0.02,0.2\n";
    let gps_csv = "t,lat\n0.00,47.0\n0.015,47.1\n";
    let mut imu_reader = CsvReader::parse(imu_csv)?;
    let mut gps_reader = CsvReader::parse(gps_csv)?;
    let mut sync = SyncPlayer::new();
    sync.add_stream("imu", "t", imu_reader.read_rows(usize::MAX)?)?;
    sync.add_stream("gps", "t", gps_reader.read_rows(usize::MAX)?)?;
    for t in [0.0, 0.01, 0.02] {
        let due = sync.advance_to(t)?;
        println!("t = {t:.2}s: {} row(s) due", due.len());
    }
    Ok(())
}
