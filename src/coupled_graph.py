"""
coupled_graph.py — Coupled Kernel-RTL Graph & Cone-of-Influence Slicer.

Links KernelGraph nodes to HardwareGraph nodes, contracts the hardware graph
to the active cone of influence for a given kernel, and computes a minimal
representative launch geometry for fast bounded verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from kernel_graph import KernelGraph
from rtl_graph import HardwareGraph, HardwareNode, HardwareEdge


@dataclass
class CrossEdge:
    kernel_node_id: str
    hardware_node_id: str
    kind: str  # "maps_to", "contends_on", "syncs_on"
    weight: float = 1.0


@dataclass
class CoupledGraph:
    kernel: KernelGraph
    hardware: HardwareGraph
    cross_edges: list[CrossEdge] = field(default_factory=list)
    minimal_slice: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel.to_dict(),
            "hardware": self.hardware.to_dict(),
            "cross_edges": [asdict(e) for e in self.cross_edges],
            "minimal_slice": self.minimal_slice,
        }


def slice_hardware_cone_of_influence(kernel: KernelGraph, hardware: HardwareGraph) -> HardwareGraph:
    """Contract HardwareGraph to only the nodes/edges exercised by the kernel."""
    req_caps = kernel.required_capabilities()
    uses_shared = kernel.metadata.get("uses_shared_memory", False)

    kept_nodes: list[HardwareNode] = []
    kept_ids: set[str] = set()
    for n in hardware.nodes:
        if n.kind == "shared_bank" and not uses_shared:
            continue
        if n.kind == "barrier_unit" and "barrier_sync" not in req_caps:
            continue
        kept_nodes.append(n)
        kept_ids.add(n.id)

    kept_edges: list[HardwareEdge] = [
        e for e in hardware.edges if e.src in kept_ids and e.dst in kept_ids
    ]

    return HardwareGraph(
        target_id=hardware.target_id,
        nodes=kept_nodes,
        edges=kept_edges,
        probe_calibrated=hardware.probe_calibrated,
        metadata={
            **hardware.metadata,
            "sliced": True,
            "original_node_count": len(hardware.nodes),
            "sliced_node_count": len(kept_nodes),
        },
    )


def compute_minimal_launch_slice(kernel: KernelGraph, hardware: HardwareGraph) -> dict[str, int]:
    """Compute the smallest launch geometry that still exercises all kernel hazards."""
    simd_width = int(hardware.metadata.get("simd_width", 4))
    has_barrier = "barrier_sync" in kernel.required_capabilities()
    has_branch = any(n.kind == "branch" for n in kernel.nodes)

    # At least 2 warps if barrier is used so inter-warp sync is exercised; otherwise 1 warp
    warps = 2 if has_barrier else 1
    threads_per_block = warps * simd_width
    # If divergent branch exists, ensure at least 2 threads in a warp
    if has_branch and threads_per_block < 2:
        threads_per_block = 2

    return {
        "blocks": 1,
        "threads_per_block": threads_per_block,
        "total_threads": threads_per_block,
    }


def build_coupled_graph(kernel: KernelGraph, hardware: HardwareGraph, slice_cone: bool = True) -> CoupledGraph:
    """Build a coupled Kernel <-> Hardware graph ready for GNN scoring."""
    hw = slice_hardware_cone_of_influence(kernel, hardware) if slice_cone else hardware
    cross_edges: list[CrossEdge] = []

    hw_by_kind: dict[str, list[HardwareNode]] = {}
    for hn in hw.nodes:
        hw_by_kind.setdefault(hn.kind, []).append(hn)

    for kn in kernel.nodes:
        if kn.kind == "entry":
            for hn in hw_by_kind.get("scheduler", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "maps_to"))
        elif kn.kind == "thread_idx":
            for hn in hw_by_kind.get("warp", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "maps_to"))
        elif kn.kind == "op":
            for hn in hw_by_kind.get("alu", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "maps_to"))
        elif kn.kind in ("mem_load", "mem_store"):
            for hn in hw_by_kind.get("global_mem", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "contends_on"))
        elif kn.kind in ("shared_load", "shared_store"):
            for hn in hw_by_kind.get("shared_bank", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "contends_on"))
        elif kn.kind == "barrier":
            for hn in hw_by_kind.get("barrier_unit", []):
                cross_edges.append(CrossEdge(kn.id, hn.id, "syncs_on"))

    minimal_slice = compute_minimal_launch_slice(kernel, hw)
    return CoupledGraph(
        kernel=kernel,
        hardware=hw,
        cross_edges=cross_edges,
        minimal_slice=minimal_slice,
    )
