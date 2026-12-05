# tpt-nova-sim Progress
License: MIT OR Apache-2.0 · (c) TPT Solutions · Edition 2024 · Determinism: same-platform bitwise

## [ ] Layer 0: Repo & Infra
- [x] Cargo workspace; crates: tpt-nova-sim (facade), -time, -sensors, -replay, -agents, -datasets (+ -py for PyO3)
- [x] Naming check (all crates prefixed `tpt-nova-sim-`)
- [x] LICENSE-MIT, LICENSE-APACHE, per-crate `license = "MIT OR Apache-2.0"`, SPDX headers
- [x] README, CONTRIBUTING (dual-license contribution clause)
- [ ] Git deps on TPT-Solutions: tpt-nova (>=0.4,<0.6), tpt-kinetix, tpt-math, tpt-anima (optional feature), tpt-nova-drivers, tpt-strata
- [x] deny.toml: allow MIT/BSD-2/BSD-3/ISC/Zlib/BSL-1.0 (+Apache-2.0 only when dual with MIT); ban GPL/AGPL/LGPL/MPL/SSPL
- [ ] CI: fmt, clippy, test, cargo-deny, Linux + Windows + macOS
- [x] vectis-domain.toml
- [x] schemas/components.nova.json, schemas/events.nova.json
- [x] drivers/ directory
- [x] Dependency-direction guard (no tpt-nova-games / -viz / -vectis deps)

## [ ] Layer 1: Deterministic Time (tpt-nova-sim-time)
- [x] `SimTime`, `TimeAnchor` components
- [x] `sim_time_step_system`, `time_scale_system`
- [x] `time_step_driver` (fixed, variable, adaptive), `rewind_driver` trait
- [x] Time scale and pause/resume
- [x] Seeded RNG; no wall-clock in sim logic
- [x] Tests: step consistency; 2x == 1x final state

## [ ] Layer 2: Replay & Logging (tpt-nova-sim-replay)
- [x] Event log format (versioned, delta-encoded)
- [x] `ReplayRecorder` + `replay_record_system`
- [x] `ReplayPlayer` + `replay_playback_system` + seek-to-tick
- [x] `replay_storage_driver` (file, in-memory ring buffer, network stream)
- [x] `replay_injection_driver`
- [x] Ghost playback (A/B vs live)
- [x] Rewind integration with Layer 1
- [x] Tests: bit-for-bit replay; 60 s record/playback/scrub

## [ ] Layer 3: Synthetic Sensors (tpt-nova-sim-sensors)
- [x] `LidarSensor`, `CameraSensor`, `ImuSensor` components (+ GPS, radar types)
- [x] `sensor_poll_system` (sim-time, decoupled rates)
- [x] `lidar_ray_cast_driver`: CPU multithreaded
- [ ] `lidar_ray_cast_driver`: GPU compute (for hot-swap)
- [x] `sensor_noise_system` + `sensor_noise_driver` (Gaussian, weather, IMU drift)
- [x] `sensor_render_system` (depth/segmentation ground truth)
- [x] Sensors query world state only (no duplicate physics from tpt-kinetix)
- [ ] Test: CPU->GPU driver hot-swap without ECS crash

## [ ] Layer 4: AI & Agents (tpt-nova-sim-agents)
- [x] `ObservationSpec` / `ActionSpec` (Gymnasium-shaped Space/Env traits)
- [x] `RlAgent` + observe/act/reward systems
- [x] Multi-agent reward shaping
- [x] `BehaviorTree` + `behavior_tree_eval_driver`
- [ ] `policy_inference_driver` (mock random, ONNX, tpt-crucible)
- [ ] Runtime policy hot-swap via tpt-nova-drivers
- [x] PyO3 Gymnasium bindings (`tpt-nova-sim-py`) + Python tests
- [x] Test: agent at fixed 100 Hz independent of render rate

## [ ] Layer 5: Datasets & Binding (tpt-nova-sim-datasets)
- [x] `TimeSeriesSource`, `DataBinding` components
- [x] `dataset_reader_driver`: CSV (MIT)
- [ ] `dataset_reader_driver`: tpt-strata (replaces Parquet; add as TPT-Solutions git dep)
- [ ] ROS bag reader (stretch)
- [x] `dataset_stream_system` (async chunks)
- [x] `data_bind_system`
- [x] Synchronized multi-stream playback; HIL streaming demo

## [ ] Integration & Importers
- [ ] Importers: urdf (quick-xml), point_cloud, strata, rosbag, sensor_calibration
- [x] Facade crate re-exports + feature flags
- [x] End-to-end example sim

## [ ] Release
- [ ] Success criteria verified (spec §9, 5 items)
- [x] `cargo deny check` clean on full tree
- [ ] Docs (rustdoc + guide), determinism caveats documented
- [ ] Changelog, tag v0.1.0, publish

## Open Items
- [ ] Confirm exact GitHub repo names/URLs for upstream crates
- [ ] Decide GPU compute backend (wgpu license check)
- [ ] Decide ONNX runtime choice (license check)
