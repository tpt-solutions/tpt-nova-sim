# drivers/

Hot-swappable driver definitions for tpt-nova-sim (spec §5, `vectis-domain.toml` `[drivers]`).

Drivers are implemented as Rust traits in the subsystem crates today:

| Trait | Crate | Implementations |
|---|---|---|
| `TimeStepDriver` | `tpt-nova-sim-time` | `FixedStep`, `VariableStep`, `AdaptiveStep` |
| `RewindDriver` | `tpt-nova-sim-time` | `ReplayPlayer` (`tpt-nova-sim-replay`) |
| `LidarRaycastDriver` | `tpt-nova-sim-sensors` | `CpuRaycastDriver`; hot-swapped through tpt-nova-drivers as `RaycastBackend` (no GPU backend) |
| `InjectionDriver` | `tpt-nova-sim-replay` | `OverwriteInjection`, `InputOnlyInjection` |
| `PolicyInferenceDriver` | `tpt-nova-sim-agents` | `RandomPolicy` (ONNX pending) |
| `BehaviorTreeEvalDriver` | `tpt-nova-sim-agents` | `RecursiveEval` |
| `DatasetReaderDriver` | `tpt-nova-sim-datasets` | `CsvReader` (tpt-strata pending) |

Drivers that ship as data (scenario configs, calibration files) are placed in this directory.
