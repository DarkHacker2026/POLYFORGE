"""
delta_gnn.py — Interventional Graph-Delta Co-Design Model for POLYFORGE.

Predicts Δlog(SIMX_CYCLES) = log(C_after / C_before) for concrete
(Software OR RTL) graph edits from:
  1. CoupledGraph (KernelGraph + HardwareGraph) message-passing features
  2. Explicit EditVector encoding the proposed software or RTL mutation

Includes baseline comparison (Random Edit & Heuristic) on the same SIMX budget.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

from coupled_graph import CoupledGraph


@dataclass(frozen=True)
class CoDesignEdit:
    """A concrete, explicit intervention on either the kernel schedule or RTL."""
    name: str
    domain: str  # "software" or "rtl"
    delta_unroll: float = 0.0
    delta_tile: float = 0.0
    delta_shared_staging: float = 0.0
    delta_warps: float = 0.0
    delta_simd: float = 0.0
    delta_banks: float = 0.0

    def to_feature_vector(self) -> list[float]:
        return [
            1.0 if self.domain == "rtl" else 0.0,
            self.delta_unroll,
            self.delta_tile,
            self.delta_shared_staging,
            self.delta_warps,
            self.delta_simd,
            self.delta_banks,
        ]


def encode_coupled_graph(cg: CoupledGraph) -> list[float]:
    """Message-passing-style structural summary of CoupledGraph."""
    k_nodes = len(cg.kernel.nodes)
    k_ops = sum(1 for n in cg.kernel.nodes if n.kind == "op")
    k_mem = sum(1 for n in cg.kernel.nodes if n.kind in ("mem_load", "mem_store"))
    k_shared = sum(1 for n in cg.kernel.nodes if n.kind in ("shared_load", "shared_store"))
    k_barriers = sum(1 for n in cg.kernel.nodes if n.kind == "barrier")
    k_div = sum(1 for n in cg.kernel.nodes if n.is_divergent)

    h_nodes = len(cg.hardware.nodes)
    h_alus = sum(1 for n in cg.hardware.nodes if n.kind == "alu")
    h_banks = sum(1 for n in cg.hardware.nodes if n.kind == "shared_bank")
    avg_lat = (
        sum(n.latency_cycles for n in cg.hardware.nodes) / max(1, h_nodes)
    )
    cross_contend = sum(1 for e in cg.cross_edges if e.kind == "contends_on")

    return [
        float(k_nodes),
        float(k_ops),
        float(k_mem),
        float(k_shared),
        float(k_barriers),
        float(k_div),
        float(h_nodes),
        float(h_alus),
        float(h_banks),
        float(avg_lat),
        float(cross_contend),
    ]


class InterventionalDeltaModel:
    """Lightweight online-updatable Delta-GNN surrogate (SGD on coupled + edit features)."""

    def __init__(self, lr: float = 0.01):
        self.lr = lr
        self.dim = 11 + 7  # 11 graph features + 7 edit features
        self.weights = [0.0] * self.dim
        self.bias = 0.0

    def _featurize(self, cg: CoupledGraph, edit: CoDesignEdit) -> list[float]:
        g_feat = encode_coupled_graph(cg)
        e_feat = edit.to_feature_vector()
        # Normalize graph counts gently
        g_norm = [math.log1p(max(0.0, x)) for x in g_feat]
        return g_norm + e_feat

    def predict_delta_log(self, cg: CoupledGraph, edit: CoDesignEdit) -> float:
        x = self._featurize(cg, edit)
        return self.bias + sum(w * xi for w, xi in zip(self.weights, x))

    def update(self, cg: CoupledGraph, edit: CoDesignEdit, actual_delta_log: float) -> float:
        x = self._featurize(cg, edit)
        pred = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
        err = pred - actual_delta_log
        self.bias -= self.lr * err
        for i in range(self.dim):
            self.weights[i] -= self.lr * err * x[i]
        return abs(err)


def compare_against_baselines(
    initial_cg: CoupledGraph,
    candidate_edits: list[CoDesignEdit],
    oracle_fn: Callable[[CoDesignEdit], float],
    budget: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Compare Delta-GNN edit selection vs. Random and Heuristic on the same SIMX budget."""
    rng = random.Random(seed)
    model = InterventionalDeltaModel(lr=0.02)

    # 1. Delta-GNN active loop
    best_gnn = 0.0
    for step in range(min(budget, len(candidate_edits))):
        if step < 2:
            edit = candidate_edits[step]
        else:
            edit = min(candidate_edits, key=lambda e: model.predict_delta_log(initial_cg, e))
        actual = oracle_fn(edit)
        model.update(initial_cg, edit, actual)
        best_gnn = min(best_gnn, actual)

    # 2. Random baseline
    sampled = rng.sample(candidate_edits, min(budget, len(candidate_edits)))
    best_random = min(oracle_fn(e) for e in sampled)

    # 3. Heuristic baseline (always pick first-N software-then-RTL edits)
    best_heur = min(oracle_fn(e) for e in candidate_edits[:budget])

    return {
        "gnn_best_delta_log": best_gnn,
        "random_best_delta_log": best_random,
        "heuristic_best_delta_log": best_heur,
    }
