"""
rtl_graph.py — Hardware Topology Graph Extractor for POLYFORGE.

Builds a typed, JSON-serializable HardwareGraph representing the underlying
architecture (cores, warps, SIMD lanes, ALUs, shared memory banks, global memory,
barrier units) and supports attaching micro-probe calibration metrics from
DiscoveryAgent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class HardwareNode:
    id: str
    kind: str  # "scheduler", "warp", "simd_lane", "alu", "shared_bank", "global_mem", "barrier_unit", "reg_file"
    capability: str = ""  # maps to rtl_analyzer CAPABILITIES: thread_id, parallel_spawn, barrier_sync, addressable_memory
    latency_cycles: float = 1.0
    bandwidth_bytes_per_cycle: float = 4.0
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class HardwareEdge:
    src: str
    dst: str
    kind: str  # "dispatch", "datapath", "mem_bus", "sync_bus"
    bandwidth: float = 1.0


@dataclass
class HardwareGraph:
    target_id: str
    nodes: list[HardwareNode] = field(default_factory=list)
    edges: list[HardwareEdge] = field(default_factory=list)
    probe_calibrated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
            "probe_calibrated": self.probe_calibrated,
            "metadata": self.metadata,
        }

    def apply_probe_calibration(self, probe_facts: dict[str, Any]) -> None:
        """Attach measured micro-probe facts (from DiscoveryAgent) to hardware nodes."""
        if not probe_facts:
            return
        self.probe_calibrated = True
        regs = probe_facts.get("registers", [])
        for n in self.nodes:
            if n.kind == "reg_file" and regs:
                n.attrs["measured_reg_count"] = len(regs)
            if "alu_latency" in probe_facts and n.kind == "alu":
                n.latency_cycles = float(probe_facts["alu_latency"])
            if "mem_latency" in probe_facts and n.kind == "global_mem":
                n.latency_cycles = float(probe_facts["mem_latency"])
            if "barrier_latency" in probe_facts and n.kind == "barrier_unit":
                n.latency_cycles = float(probe_facts["barrier_latency"])


def build_hardware_graph(
    target_id: str = "vortex",
    num_warps: int = 4,
    simd_width: int = 4,
    shared_banks: int = 4,
) -> HardwareGraph:
    """Construct a parameterized HardwareGraph for a target architecture."""
    hg = HardwareGraph(
        target_id=target_id,
        metadata={
            "num_warps": num_warps,
            "simd_width": simd_width,
            "shared_banks": shared_banks,
        },
    )

    sched_id = "hw_scheduler"
    hg.nodes.append(HardwareNode(
        id=sched_id, kind="scheduler", capability="parallel_spawn", latency_cycles=1.0
    ))

    bar_id = "hw_barrier"
    hg.nodes.append(HardwareNode(
        id=bar_id, kind="barrier_unit", capability="barrier_sync", latency_cycles=2.0
    ))

    gmem_id = "hw_global_mem"
    hg.nodes.append(HardwareNode(
        id=gmem_id, kind="global_mem", capability="addressable_memory",
        latency_cycles=20.0, bandwidth_bytes_per_cycle=16.0,
    ))

    reg_id = "hw_reg_file"
    hg.nodes.append(HardwareNode(
        id=reg_id, kind="reg_file", capability="thread_id", latency_cycles=1.0,
        attrs={"num_regs": 32},
    ))

    for b in range(shared_banks):
        bank_id = f"hw_shared_bank_{b}"
        hg.nodes.append(HardwareNode(
            id=bank_id, kind="shared_bank", capability="addressable_memory", latency_cycles=2.0
        ))

    for w in range(num_warps):
        w_id = f"hw_warp_{w}"
        hg.nodes.append(HardwareNode(
            id=w_id, kind="warp", capability="thread_id", latency_cycles=1.0
        ))
        hg.edges.append(HardwareEdge(src=sched_id, dst=w_id, kind="dispatch"))
        hg.edges.append(HardwareEdge(src=w_id, dst=bar_id, kind="sync_bus"))

        for l in range(simd_width):
            alu_id = f"hw_alu_w{w}_l{l}"
            hg.nodes.append(HardwareNode(
                id=alu_id, kind="alu", capability="thread_id", latency_cycles=1.0
            ))
            hg.edges.append(HardwareEdge(src=w_id, dst=alu_id, kind="datapath"))
            hg.edges.append(HardwareEdge(src=alu_id, dst=reg_id, kind="datapath"))
            hg.edges.append(HardwareEdge(src=alu_id, dst=gmem_id, kind="mem_bus"))
            if shared_banks > 0:
                hg.edges.append(HardwareEdge(
                    src=alu_id, dst=f"hw_shared_bank_{l % shared_banks}", kind="mem_bus"
                ))

    return hg
