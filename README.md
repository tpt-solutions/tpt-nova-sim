# tpt-nova-sim

Simulation domain extension for [tpt-nova](https://github.com/tpt-solutions/tpt-nova). It adds deterministic, rewindable time; synthetic sensors; frame-accurate replay; RL environment primitives; and real-world dataset binding.

Status: **pre-release (0.1.0, unpublished).** See [TODO.md](TODO.md) for what is done and what is pending.

## Crates

| Crate | Purpose |
|---|---|
| `tpt-nova-sim` | Facade: re-exports every subsystem behind features |
| `tpt-nova-sim-time` | `SimTime`, tick drivers, `RateClock`, seeded `SimRng` |
| `tpt-nova-sim-sensors` | LiDAR, camera, and IMU models; noise; raycast backends |
| `tpt-nova-sim-replay` | Versioned, delta-encoded replay log with keyframes; recorder; player; bounded in-memory ring; ghost diff |
| `tpt-nova-sim-agents` | Gymnasium-style spaces and envs; RL agent; behavior trees; policy hot-swap |
| `tpt-nova-sim-datasets` | CSV ingestion; background streams; data binding; synchronized playback |
| `tpt-nova-sim-importers` | URDF kinematic trees, ASCII PLY / XYZ point clouds, sensor calibration |
| `tpt-nova-sim-py` | PyO3 bindings: `SimClock`, `run_episode` |

## Quick start

```sh
cargo run -p tpt-nova-sim --example end_to_end
```

```rust
use std::time::Duration;
use tpt_nova_sim::time::{SimTime, sim_time_step_system};

let mut sim = SimTime::new(Duration::from_millis(10))?; // 100 Hz
sim_time_step_system(&mut sim, 1);
```

## Determinism

Same seed and same inputs produce the same state on the same platform, bit for bit. Floating-point results are not guaranteed to match across different CPUs or operating systems. Simulation logic never reads the wall clock.

## Layout

- `spec.txt`: design specification
- `schemas/`: component and event schemas for the tpt-nova ECS
- `vectis-domain.toml`: Vectis domain manifest
- `deny.toml`: license and source policy
- `scripts/check_workspace.py`: naming and dependency-direction guards

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
