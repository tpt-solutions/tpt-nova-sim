# Contributing to tpt-nova-sim

Thanks for your interest. Before you start:

1. Read `spec.txt` for the design and the dependency policy.
2. Check `TODO.md` for open work. Items marked with a pending decision need a maintainer's call first.

## Development

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-features
cargo test --workspace --no-default-features
python scripts/check_workspace.py
```

Python bindings are built with [maturin](https://www.maturin.rs/) from `crates/tpt-nova-sim-py`:

```sh
maturin develop --release
```

## Rules

- **Naming:** every crate starts with `tpt-nova-sim-` (the facade `tpt-nova-sim` is the only exception).
- **Dependency direction:** do not depend on `tpt-nova-games`, `tpt-nova-viz`, or `tpt-vectis`.
- **Licenses:** dependencies must satisfy `deny.toml`. Do not add GPL, AGPL, LGPL, MPL, or SSPL code.
- **Determinism:** simulation logic must not read the wall clock. Derive all timing from ticks, and use `SimRng` for randomness.
- **Tests:** new behaviour needs tests. Determinism-related changes need a test that compares bit patterns, not approximate values.

## Licensing of contributions

This project is licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
