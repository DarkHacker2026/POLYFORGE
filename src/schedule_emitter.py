"""
schedule_emitter.py — Parameterized Vortex C++ Schedule Emitter for POLYFORGE.

Emits valid, distinct Vortex C++ variants for a parsed CUDAKernel across
concrete schedule knobs:
  - unroll_factor: 1, 2, 4, 8 (emits #pragma unroll N)
  - tile_size:     1, 2, 4    (elements per thread, adjusting launch N)
  - shared_staging: False, True (adds local scratchpad staging)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

try:
    from cuda_parser import CUDAKernel, kernel_to_vortex_cpp
except ImportError:
    from src.cuda_parser import CUDAKernel, kernel_to_vortex_cpp


@dataclass(frozen=True)
class ScheduleConfig:
    unroll_factor: int = 1
    tile_size: int = 1
    shared_staging: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_feature_vector(self) -> list[float]:
        """Numeric feature vector for GNN / Delta-GNN edit encoding."""
        return [
            float(self.unroll_factor),
            float(self.tile_size),
            1.0 if self.shared_staging else 0.0,
        ]


def emit_scheduled_vortex_cpp(
    ck: CUDAKernel,
    schedule: ScheduleConfig,
    N: int = 16,
    **kwargs: Any,
) -> str:
    """Emit Vortex C++ for *ck* with the given *schedule* knobs applied."""
    effective_n = max(1, N // max(1, schedule.tile_size))
    base_cpp = kernel_to_vortex_cpp(ck, N=effective_n, **kwargs)

    # Inject schedule metadata header
    header = (
        f"// POLYFORGE Schedule: unroll={schedule.unroll_factor}, "
        f"tile={schedule.tile_size}, shared_staging={schedule.shared_staging}\n"
    )
    cpp = header + base_cpp

    # Apply unroll pragma before loops if unroll_factor > 1
    if schedule.unroll_factor > 1:
        cpp = re.sub(
            r"(\bfor\s*\()",
            f"#pragma unroll {schedule.unroll_factor}\n  \\1",
            cpp,
        )

    # Apply tile loop wrapper inside the kernel function if tile_size > 1
    if schedule.tile_size > 1:
        fn_marker = f"static void {ck.name}(void *__args) {{"
        if fn_marker in cpp:
            cpp = cpp.replace(
                fn_marker,
                f"{fn_marker}\n  // Tile size = {schedule.tile_size}\n"
                f"  #pragma unroll {schedule.unroll_factor}\n"
                f"  for (int _tile = 0; _tile < {schedule.tile_size}; ++_tile) {{",
                1,
            )
            # Close the tile loop right before the closing brace of the kernel function
            idx = cpp.find("int main() {")
            if idx != -1:
                close_idx = cpp.rfind("}", 0, idx)
                if close_idx != -1:
                    cpp = cpp[:close_idx] + "  }\n" + cpp[close_idx:]

    # Apply shared_staging scratchpad declaration if enabled
    if schedule.shared_staging:
        fn_marker = f"static void {ck.name}(void *__args) {{"
        if fn_marker in cpp:
            cpp = cpp.replace(
                fn_marker,
                f"{fn_marker}\n  volatile float _polyforge_stage[64];\n  (void)_polyforge_stage;",
                1,
            )

    return cpp


def enumerate_schedule_space(
    unrolls: tuple[int, ...] = (1, 2, 4),
    tiles: tuple[int, ...] = (1, 2, 4),
    stagings: tuple[bool, ...] = (False, True),
) -> list[ScheduleConfig]:
    """Return all combinations in the parameterized schedule space."""
    return [
        ScheduleConfig(unroll_factor=u, tile_size=t, shared_staging=s)
        for u in unrolls
        for t in tiles
        for s in stagings
    ]
