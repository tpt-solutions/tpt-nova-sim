# Changelog

## Unreleased (0.1.0 in progress)

- Workspace with the facade crate and six subsystem crates (`time`, `sensors`, `replay`, `agents`, `datasets`, `importers`) plus the PyO3 bindings (`py`).
- **time:** `SimTime`, fixed / variable / adaptive step drivers, `RateClock` (integer-exact fixed-rate events), seeded `SimRng`.
- **sensors:** LiDAR, camera (depth, segmentation, normal), IMU with bias drift, GPS, radar; Gaussian and weather noise; multithreaded CPU raycast backend.
- **replay:** versioned binary log with XOR-delta state encoding and keyframes; recorder; player with seek; `RewindDriver` impl; bounded in-memory `FrameRing` that evicts only up to a keyframe; ghost diff.
- **agents:** Gymnasium-style spaces and `Env`; `RlAgent`; hot-swappable policy slot; fixed-rate episode runner; behavior trees with a swappable evaluator.
- **datasets:** CSV reader; background `DatasetStream`; `data_bind_system`; `SyncPlayer` for lock-step playback.
- **importers:** URDF, ASCII PLY, XYZ, sensor calibration.
- **py:** `SimClock` and `run_episode` for Gymnasium-style Python environments.

- **Licensing:** `target-lexicon` (pulled in by pyo3) is patched to the MIT-only replacement `tpt-solutions/target-lexicon-mit`, pinned to a commit, so `cargo deny check` passes. Workspace MSRV is now 1.95 to match that crate.

Not yet implemented: GPU raycast, tpt-strata and ROS bag readers and importers, ONNX policy inference, runtime hot-swap through `tpt-nova-drivers`.
