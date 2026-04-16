# ins_fusion_lab

Low-cost vehicle GNSS/IMU/odometer fusion scaffold for tunnel and short GNSS-outage prediction.

Toolchain baseline:

- C++20
- CMake 3.20+
- vendored `pybind11`
- Python replay and visualization tools via `requirements.txt`

## Current scope

The repository is intentionally starting with a lightweight 3D structure:

- 3D nominal state with `p/v/q`
- vehicle-focused bias and odometer scale hooks
- replay CLI target
- optional pybind11 binding target
- Python-side notebook and Streamlit placeholders

The current C++ filter implementation is a scaffold, not the final navigation solution. It already exposes the target interfaces needed for the next steps:

- IMU-driven nominal propagation
- wheel-speed update hook
- projected GNSS position update hook
- static ZUPT/ZARU-style update hook
- C++ readers for the current wheel-speed, IMU, and GNSS JSON log formats
- local-frame projection from WGS84 fix data to NED-like local coordinates
- unified replay event stream for offline playback
- per-step debug history with innovations, NIS, gates, and mode flags

## Dependency strategy

The initial project does not require `vcpkg`.

- `pybind11` stays vendored in [`extern/pybind11`](/Users/icaner/Project/ins-fusion-lab/extern/pybind11)
- `Eigen3` is planned as a vendored dependency in `extern/eigen`, with optional future fallback to a system package
- `nlohmann/json` is planned as a vendored dependency in `extern/nlohmann_json`, with optional future fallback to a system package
- Python analysis tools stay in [`requirements.txt`](/Users/icaner/Project/ins-fusion-lab/requirements.txt)

This keeps the first build reproducible and avoids making the project depend on a global package manager before the dependency set actually becomes heavy.

Recommended submodule additions for the next step:

```bash
git submodule add https://github.com/eigenteam/eigen-git-mirror.git extern/eigen
git submodule add https://github.com/nlohmann/json.git extern/nlohmann_json
git submodule update --init --recursive
```

## Layout

```text
app/                 replay CLI
bindings/            pybind11 module target
cpp_core/            core headers and sources
data/                raw and replay inputs
extern/              vendored third-party code
python/              notebooks and local tooling
runs/                local outputs and experiment artifacts
```

## Build

Configure and build the replay app:

```bash
cmake -S . -B build
cmake --build build -j
./build/app/ins_fusion_replay
```

Enable Python bindings when needed:

```bash
cmake -S . -B build -DINS_FUSION_BUILD_PYTHON=ON
cmake --build build -j
```

Load the current raw log formats and print a dataset summary:

```bash
./build/app/ins_fusion_replay \
  /path/to/J2E_carspeed.txt \
  /path/to/J2E_engineGyroAccelInfo.txt \
  /path/to/J2E_gnssInfoJson.txt
```

Run the Python-side replay analysis template:

```bash
PYTHONPATH=build_py/bindings:python .venv/bin/python python/notebooks/replay_debug_template.py
```

## Next implementation steps

- add readers/adapters for the existing wheel speed, IMU, and GNSS JSON logs
- add local ENU/NED projection and unified replay event merging
- replace the placeholder GNSS blend with the first full 3D-lite ESKF measurement update
- add gate diagnostics, outage masks, and offline evaluation metrics
