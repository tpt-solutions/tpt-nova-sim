#!/usr/bin/env python3
"""Workspace guards for tpt-nova-sim.

1. Naming: every workspace crate starts with `tpt-nova-sim-`, except the facade `tpt-nova-sim`.
2. Dependency direction: no crate may depend on tpt-nova-games, tpt-nova-viz, or tpt-vectis
   (spec §3). tpt-vectis is build-time only and must not appear in any [dependencies] table.

Exits non-zero on any violation. Uses only the standard library (Python 3.11+ for tomllib).
"""

import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FACADE = "tpt-nova-sim"
PREFIX = "tpt-nova-sim-"
FORBIDDEN_DEPS = {"tpt-nova-games", "tpt-nova-viz", "tpt-vectis"}
DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def load(path: pathlib.Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def main() -> int:
    problems: list[str] = []
    root_manifest = load(ROOT / "Cargo.toml")
    members = root_manifest.get("workspace", {}).get("members", [])
    if not members:
        problems.append("Cargo.toml: no workspace members found")

    for member in members:
        manifest_path = ROOT / member / "Cargo.toml"
        manifest = load(manifest_path)
        name = manifest["package"]["name"]
        rel = manifest_path.relative_to(ROOT).as_posix()

        if name != FACADE and not name.startswith(PREFIX):
            problems.append(f"{rel}: crate '{name}' must start with '{PREFIX}' (or be '{FACADE}')")

        for table in DEP_TABLES:
            for dep in manifest.get(table, {}):
                if dep in FORBIDDEN_DEPS:
                    problems.append(f"{rel}: [{table}] depends on forbidden crate '{dep}'")

    if problems:
        print("workspace check FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"workspace check OK: {len(members)} crates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
