# POLYFORGE

**POLYFORGE** is a CUDA-to-Vortex RISC-V kernel compiler and **Interventional Graph-Delta Co-Design** framework. It lowers CUDA kernels to Vortex C++, verifies semantics with an independent Clang AST Oracle, and models coupled `(Kernel ↔ RTL)` graph edits to co-optimize software schedules and hardware configurations.

---

## Architecture

### 1. Offline-Capable Compilation & Zero-Trust Verification
- **Frontend (`src/cuda_parser.py`)**: Extracts kernel IR from CUDA source using an LLM (optional) with an automatic offline regex/AST fallback (`MockProvider`)—no API key required.
- **Clang AST Oracle (`src/clang_evaluator.py`)**: Independently evaluates kernel expressions against raw CUDA source, supporting arithmetic, bitwise (`&`, `|`, `^`, `<<`, `>>`), logical (`&&`, `||`), and C++ integer division semantics.
- **API Server (`server.py`)**: FastAPI backend with isolated per-request temporary artifact directories (`POLYFORGE_ARTIFACT_DIR`).

### 2. Interventional Graph-Delta Co-Design
- **Kernel Graph (`src/kernel_graph.py`)**: Extracts a typed Control/Dataflow Graph (`KernelGraph`) from CUDA source and infers required hardware capabilities.
- **Hardware Graph (`src/rtl_graph.py`)**: Builds a parameterized `HardwareGraph` (scheduler, warps, SIMD ALUs, register file, shared memory banks, global memory, barrier unit) with `DiscoveryAgent` micro-probe calibration hooks.
- **Coupled Graph & Slicer (`src/coupled_graph.py`)**: Links `KernelGraph ↔ HardwareGraph` via `CrossEdge`s, slices the hardware graph to the active **cone of influence**, and computes the **minimal representative launch slice** for fast bounded verification.
- **Parameterized Schedule Emitter (`src/schedule_emitter.py`)**: Emits Vortex C++ variants across `(unroll_factor, tile_size, shared_staging)` on top of `kernel_to_vortex_cpp`.
- **Interventional Delta-GNN (`src/delta_gnn.py`)**: Predicts $\Delta \log(\text{cycles})$ for explicit `(Software OR RTL)` `CoDesignEdit`s and benchmarks against Random and Heuristic baselines on the same evaluation budget.

---

## Quick Start

### 1. Run the Co-Design Experiment
```bash
python3 src/run_codesign_experiment.py
```

### 2. Run the Compiler Pipeline (Offline Mode)
```bash
python3 vortex_compile.py saxpy_demo.cu
```

> **Note on Vortex SIMX Linking**: Full `.vxbin` linking in `make run-simx` requires Vortex's custom `llvm-vortex` (`+xvortex`) and `libcrt32`/`libcrt64` toolchain (e.g., built via [VOLT](https://github.com/vortexgpgpu/Volt)).

---

## Verified End-to-End SIMX Results (Vortex 3.0 + VOLT)

| Kernel | `SIMX_RESULT` | `SIMX_CYCLES` | Status |
| :--- | :--- | :--- | :--- |
| `saxpy_demo.cu` | `0` (`SIMX_EXPECTED=0`) | `2481` | **Passed** |
| `examples/vectorAdd.cu` | `0` (`SIMX_EXPECTED=0`) | `2484` | **Passed** |
| `examples/mandelbrot_shader.cu` | `0` (`SIMX_EXPECTED=0`) | `2268` | **Passed** |

Offline checks:
- `demo_offline.py`: **8/8** hardened oracle race tests passed
- `tests/test_codesign_pipeline.py`: **2/2** co-design unit tests passed (`saxpy`: `7` kernel nodes, `28 → 23` sliced hardware nodes, `39` cross edges)

---

## Project Structure
```text
polyforge/
├── src/
│   ├── kernel_graph.py           # Kernel CDFG extractor
│   ├── rtl_graph.py              # Parameterized HardwareGraph + probe calibration
│   ├── coupled_graph.py          # Coupled Kernel<->RTL graph & cone-of-influence slicer
│   ├── schedule_emitter.py       # Parameterized Vortex C++ schedule emitter
│   ├── delta_gnn.py              # Interventional Graph-Delta Co-Design model
│   ├── run_codesign_experiment.py# End-to-end co-design & baseline benchmark
│   ├── clang_evaluator.py        # Independent Clang AST expression evaluator
│   ├── cuda_parser.py            # CUDA kernel parser & Vortex C++ lowering
│   └── ...
├── vortex_compile.py             # CLI compiler pipeline (offline + WSL2/Linux)
├── server.py                     # FastAPI backend (isolated per-request artifacts)
└── saxpy_demo.cu                 # Sample CUDA SAXPY kernel
```
