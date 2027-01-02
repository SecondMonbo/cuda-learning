# CUDA 3DGS Renderer

This stage builds a CUDA renderer from the tile-binning exercise. It supports
`.splat` scenes, JSON configuration, PPM output, a Windows interactive viewer,
and CUDA-backed renderer tests.

## Requirements

- Windows x64 or Linux x64
- NVIDIA GPU with a CUDA-capable driver
- A CUDA Toolkit version supported by the installed C++ compiler
- CMake 3.24 or newer

CUB is used from the CUDA Toolkit; no separate CUB download is required.

## Build

Run these commands from this directory in a terminal where CMake can find the
C++ compiler and CUDA Toolkit. On Windows, use a Visual Studio Developer
PowerShell or configure the Visual Studio generator explicitly:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

For a Visual Studio generator, use `cmake -S . -B build -G "Visual Studio 17 2022" -A x64` and omit `-DCMAKE_BUILD_TYPE`.

To run the GPU tests on a machine with a working CUDA device:

```powershell
ctest --test-dir build -C Release --output-on-failure
```

The test suite includes host-side scene/JSON parsing checks and GPU comparisons
against a small CPU reference renderer for empty scenes, near-to-far compositing,
non-tile-aligned dimensions, zero visible intersections, and a large Gaussian
whose center is outside the viewport. The CUDA test requires an available
NVIDIA device.

## Run

Render the built-in sample to a PPM image:

```powershell
.\build\Release\simple_renderer.exe --config .\config.json --ppm
```

Use the interactive viewer or benchmark mode:

```powershell
.\build\Release\simple_renderer.exe --config .\config.json --viewer
.\build\Release\simple_renderer.exe --config .\config.json --benchmark
```

Benchmark totals include the final device-to-host image copy; projection,
preparation, and rasterization are reported separately.

The checked-in [Nike sample render](./test-results/nike_render_rtx4080super.ppm)
was generated with CUDA Toolkit 12.8 on an NVIDIA GeForce RTX 4080 SUPER using:

```bash
./build/simple_renderer --config ./scenes/nike.json --ppm \
  --out ./test-results/nike_render_rtx4080super.ppm
```

To render a `.splat` file, set `splat_file` in a JSON config to its path. Relative
scene paths are resolved relative to that JSON file. This submission includes
`data/nike.splat` and a ready-to-run config at `scenes/nike.json`:

```powershell
.\build\Release\simple_renderer.exe --config .\scenes\nike.json --ppm
```

For a single-configuration generator on Linux, use
`./build/simple_renderer --config ./scenes/nike.json --ppm`. The interactive
viewer is Windows-only; PPM output is the supported headless rendering path on
both platforms.

## Validation boundary

The renderer and GPU tests must be built and run on a CUDA-enabled machine.
Without an NVIDIA device or CUDA Toolkit, this workspace can only validate
host-side code and inspect the CUDA implementation; it cannot confirm device
compilation, kernel execution, or GPU image output.

## Code review guide

See [class-diagram.puml](./class-diagram.puml) for the core data types,
`RenderPipeline`, and file-level APIs. Read the project in this order:

1. `CMakeLists.txt`, this README, and `scenes/nike.json` for build targets,
   commands, and the sample scene configuration.
2. `src/main.cu` for the CLI and the top-level render flow.
3. `include/scene_config.h` and `src/scene_config.cpp`, then
   `include/scene.h` / `src/scene.cpp` and
   `include/json_reader.h` / `src/json_reader.cpp` for configuration and input.
4. `include/simple_types.h` and `include/math.cuh` for shared data and math;
   then `include/exercises/projection.cuh`, `sh.cuh`, `pixel.cuh`,
   `blend.cuh`, `tiles.cuh`, and `tile_sort.cuh` for the rendering algorithm.
5. `include/kernels.h` and `src/kernels.cu` for CUDA kernels and launch wrappers.
6. `include/render_pipeline.h` and `src/render_pipeline.cu` for GPU resource
   ownership and per-frame orchestration.
7. `include/image.h` / `src/image.cpp` and
   `include/realtime_viewer.h` / `src/realtime_viewer.cpp` for output and UI.
8. `tests/scene_io_tests.cpp` and `tests/renderer_cuda_tests.cu` for host-side
   input tests and GPU rendering checks. `include/cuda_check.h` defines the
   CUDA error-checking macro used by the runtime code.
