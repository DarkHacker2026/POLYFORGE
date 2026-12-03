"""
kernel_graph.py — Kernel Control/Dataflow Graph (CDFG) Extractor for POLYFORGE.

Converts a CUDA kernel source or parsed IR dict into a typed, JSON-serializable
graph (nodes + edges) suitable for GNN-based hardware-software co-optimization
and cone-of-influence slicing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class KernelNode:
    id: str
    kind: str  # "entry", "thread_idx", "op", "mem_load", "mem_store", "shared_load", "shared_store", "barrier", "branch"
    op: str = ""
    dtype: str = "unknown"
    is_divergent: bool = False
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class KernelEdge:
    src: str
    dst: str
    kind: str  # "data", "control", "memory", "sync"


@dataclass
class KernelGraph:
    kernel_name: str
    nodes: list[KernelNode] = field(default_factory=list)
    edges: list[KernelEdge] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
            "metadata": self.metadata,
        }

    def required_capabilities(self) -> set[str]:
        """Return the set of hardware capabilities required by this kernel graph."""
        caps = {"addressable_memory"}
        for n in self.nodes:
            if n.kind == "thread_idx":
                caps.add("thread_id")
                caps.add("parallel_spawn")
            elif n.kind == "barrier":
                caps.add("barrier_sync")
        return caps


def extract_kernel_graph_from_source(cuda_source: str, kernel_name: str = "kernel") -> KernelGraph:
    """Extract a KernelGraph directly from CUDA source code."""
    kg = KernelGraph(kernel_name=kernel_name)
    entry_id = "k_entry"
    kg.nodes.append(KernelNode(id=entry_id, kind="entry", op="launch"))

    prev_ctrl = entry_id
    node_idx = 0

    def next_id(prefix: str) -> str:
        nonlocal node_idx
        node_idx += 1
        return f"{prefix}_{node_idx}"

    # Strip comments
    clean = re.sub(r"//.*", "", cuda_source)
    clean = re.sub(r"/\*.*?\*/", "", clean, flags=re.DOTALL)

    # Detect thread indexing
    if re.search(r"\b(threadIdx|blockIdx|blockDim|gridDim)\b", clean):
        tid_id = next_id("tid")
        dims = []
        for d in ("x", "y", "z"):
            if re.search(rf"\.(?:{d})\b", clean):
                dims.append(d)
        kg.nodes.append(KernelNode(
            id=tid_id,
            kind="thread_idx",
            op="compute_tid",
            attrs={"dims": dims or ["x"]},
        ))
        kg.edges.append(KernelEdge(src=prev_ctrl, dst=tid_id, kind="control"))
        prev_ctrl = tid_id

    # Detect shared memory declarations
    has_shared = bool(re.search(r"__shared__\s+", clean))
    kg.metadata["uses_shared_memory"] = has_shared

    # Scan statements line by line for ops, memory, branches, barriers
    for line in clean.splitlines():
        stmt = line.strip()
        if not stmt or stmt.startswith("#") or stmt.startswith("__global__"):
            continue

        if "__syncthreads" in stmt:
            bid = next_id("barrier")
            kg.nodes.append(KernelNode(id=bid, kind="barrier", op="__syncthreads"))
            kg.edges.append(KernelEdge(src=prev_ctrl, dst=bid, kind="sync"))
            prev_ctrl = bid
            continue

        if re.match(r"if\s*\(", stmt):
            brid = next_id("branch")
            kg.nodes.append(KernelNode(
                id=brid,
                kind="branch",
                op="if",
                is_divergent="threadIdx" in stmt,
                attrs={"expr": stmt[:80]},
            ))
            kg.edges.append(KernelEdge(src=prev_ctrl, dst=brid, kind="control"))
            prev_ctrl = brid
            continue

        # Array writes (stores)
        if re.search(r"\w+\s*\[[^\]]+\]\s*=", stmt):
            kind = "shared_store" if has_shared and "s_" in stmt else "mem_store"
            sid = next_id("store")
            kg.nodes.append(KernelNode(id=sid, kind=kind, op="store", attrs={"expr": stmt[:80]}))
            kg.edges.append(KernelEdge(src=prev_ctrl, dst=sid, kind="memory"))
            prev_ctrl = sid

        # Array reads (loads)
        if re.search(r"=\s*[^;]*\w+\s*\[[^\]]+\]", stmt):
            kind = "shared_load" if has_shared and "s_" in stmt else "mem_load"
            lid = next_id("load")
            kg.nodes.append(KernelNode(id=lid, kind=kind, op="load", attrs={"expr": stmt[:80]}))
            kg.edges.append(KernelEdge(src=prev_ctrl, dst=lid, kind="memory"))
            prev_ctrl = lid

        # Arithmetic ops
        for op_sym, op_name in [("+", "add"), ("-", "sub"), ("*", "mul"), ("/", "div")]:
            if op_sym in stmt and not stmt.startswith("//"):
                oid = next_id("op")
                kg.nodes.append(KernelNode(id=oid, kind="op", op=op_name))
                kg.edges.append(KernelEdge(src=prev_ctrl, dst=oid, kind="data"))
                break

    return kg
