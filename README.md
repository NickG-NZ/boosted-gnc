<p align="center">
  <img src="docs/hero.png" alt="boosted-gnc" width="100%">
</p>

<h1 align="center">boosted-gnc</h1>

<p align="center">
  Convex optimization driven guidance, navigation and control for landing rockets and aircraft.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white" alt="Python 3.13+">
  <img src="https://img.shields.io/badge/rust-2024%20edition-CE422B?logo=rust&logoColor=white" alt="Rust 2024 edition">
  <img src="https://img.shields.io/badge/typescript-5.6-3178C6?logo=typescript&logoColor=white" alt="TypeScript 5.6">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"></a>
</p>

---

## Overview

boosted-gnc is two things:

1. **A simulation environment.** A fast, light flight simulator written in Rust, covering vehicle dynamics,
   environment models and telemetry.
2. **A library of modern flight control.** Minimal, readable implementations of state-of-the-art
   sequential convex optimization-based guidance and control for aircraft and rocket booster landing.

## Highlights

- 🦀 Fast simulation engine written in Rust, with Python bindings
- 🚀 Vehicle dynamics including aerodynamics, thrust vector control and variable mass
- 🌬️ Realistic environments: atmosphere, drag, wind shear and repeatable gusts
- 📐 Convex optimization trajectory planning with G-FOLD and SCvx



- 🎯 Model predictive control for closed-loop tracking and in-flight re-planning
- 🧩 Minimal implementations: each algorithm lives in a single, self-contained module
- 🌐 3D browser visualization for replaying and comparing flights
- ⚙️ Vehicles and scenarios defined in plain JSON

## Demo

**SCvx** landing with drag, +20% C_D error and gusty wind, tracked by MPC with 2 Hz re-planning:

[![Short SCvx booster landing replay](docs/scvx-landing-preview.gif)](docs/scvx-landing-short.mp4)

[Watch the 14-second cut](docs/scvx-landing-short.mp4) · [Full-length replay](https://github.com/user-attachments/assets/c1ecb7df-4ab0-4165-9dc0-3fc33abc0117)

**G-FOLD** landing in atmosphere, tracked by MPC with 2 Hz re-planning:

[docs/gfold-landing.mp4](docs/gfold-landing.mp4)



## Quick start

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/), a Rust toolchain with `cargo` on `PATH`, and Node.js (`npm`)
for the viewer. `uv sync` builds the Rust guidance, control and sim in `sim/` (see [sim/README.md](sim/README.md)) and
rebuilds it when its sources change. The three.js viewer is TypeScript in `web/src/`; `run.py --serve` compiles it to
`web/js/` when the build is missing or stale (or run `cd web && npm install && npm run build`, `npm run watch` while
editing).

```bash
uv sync
uv run python run.py --serve     # open the viewer at http://127.0.0.1:8000
```

From the viewer, **Run selected** or **Run all** re-solves and re-simulates in the background and reloads with the
new results.

### Command line

```bash
uv run python run.py                          # solve and simulate every case
uv run python run.py --only "CASE NAME"       # re-run a single case
uv run python run.py missions/spec_test_case/scenario.json    # use a different mission
cd sim && cargo test                          # run the test suite (Rust)
uv run pytest                                 # Python bindings smoke test
```

Results are written to `web/data/results.json`, and each run's truth telemetry to
`artifacts/<mission>/<case>.telemetry.json` (`--artifacts ''` to skip).

## Configuration

Vehicles and scenarios are plain JSON.

| Path | Contents |
|---|---|
| `vehicles/` | Mass, Isp, max thrust, throttle limits, gimbal limits, reference area, C_D, geometry |
| `missions/<name>/scenario.json` | Initial state, environment, constraints, solver settings, and the list of sim cases |

Each sim case chooses a guidance law, a controller and the truth conditions it flies against:

```json
{
  "name": "SCvx · gusty wind · re-plan 2 Hz · MPC",
  "plan": "scvx",
  "controller": "mpc",
  "replan_hz": 2.0,
  "truth": {
    "drag": true,
    "cd_scale": 1.2,
    "isp_scale": 0.99,
    "wind": {"mean": [0, 0, 8], "shear": 0.14, "gust_sigma": 1.5, "gust_length": 200, "seed": 1}
  }
}
```

| Field | Options |
|---|---|
| `plan` | `gfold`, `scvx` |
| `controller` | `cascade`, `mpc` |
| `replan_hz` | Re-planning rate in flight (omit for a fixed plan) |
| `truth.wind` | Constant vector `[up, x, y]` in m/s, or a shear + gust model |

Guidance never sees the truth model; it plans with the scenario's nominal environment.

### Attitude constraints

Optional keys in a scenario's `constraints` block. Penalties are soft (in fuel-equivalent kg), so they never make a
plan infeasible.

| Key | Effect |
|---|---|
| `constrain_initial_attitude` | First planned thrust direction must match the current body axis |
| `initial_attitude_tol_deg` | Allowed deviation from the body axis for that first thrust (0 = exact) |
| `end_tilt_penalty_kg_per_deg`, `end_tilt_nodes` | Penalizes tilt over the final nodes, so the vehicle lands upright |
| `rotation_rate_penalty` | Penalizes how fast the thrust direction rotates (kg per (deg/s)² per second) |
| `slack_penalty_kg_per_pct` | Keeps the planned thrust physically achievable when the penalties above are used |

## License

Released under the [MIT License](LICENSE).
