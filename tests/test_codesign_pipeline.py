import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kernel_graph import extract_kernel_graph_from_source
from rtl_graph import build_hardware_graph
from coupled_graph import build_coupled_graph
from delta_gnn import CoDesignEdit, InterventionalDeltaModel, compare_against_baselines


class TestCoDesignPipeline(unittest.TestCase):
    def test_kernel_and_coupled_graph_slicing(self):
        src = (ROOT / "saxpy_demo.cu").read_text(encoding="utf-8")
        kg = extract_kernel_graph_from_source(src, "saxpy")
        self.assertGreater(len(kg.nodes), 0)
        self.assertGreater(len(kg.edges), 0)

        hg = build_hardware_graph("vortex", num_warps=4, simd_width=4, shared_banks=4)
        cg = build_coupled_graph(kg, hg, slice_cone=True)
        self.assertLess(
            cg.hardware.metadata["sliced_node_count"],
            cg.hardware.metadata["original_node_count"],
        )
        self.assertGreater(len(cg.cross_edges), 0)
        self.assertEqual(cg.minimal_slice["total_threads"], 4)

    def test_delta_gnn_and_baselines(self):
        src = (ROOT / "saxpy_demo.cu").read_text(encoding="utf-8")
        kg = extract_kernel_graph_from_source(src, "saxpy")
        hg = build_hardware_graph("vortex")
        cg = build_coupled_graph(kg, hg)

        edits = [
            CoDesignEdit("unroll_4", "software", delta_unroll=3.0),
            CoDesignEdit("tile_2", "software", delta_tile=1.0),
            CoDesignEdit("banks_8", "rtl", delta_banks=4.0),
            CoDesignEdit("simd_8", "rtl", delta_simd=4.0),
        ]
        model = InterventionalDeltaModel(lr=0.05)
        err = model.update(cg, edits[0], -0.15)
        self.assertGreaterEqual(err, 0.0)

        res = compare_against_baselines(
            cg, edits, lambda e: -0.12 * e.delta_simd - 0.04 * e.delta_unroll, budget=4
        )
        self.assertIn("gnn_best_delta_log", res)
        self.assertIn("random_best_delta_log", res)
        self.assertIn("heuristic_best_delta_log", res)

    def test_unmodeled_shared_kernel_is_unverified_not_pass(self):
        import vortex_compile
        shared_cu = """
        __global__ void shared_reduce(float *out, const float *in) {
            __shared__ float tile[64];
            int tid = threadIdx.x;
            tile[tid] = in[tid];
            __syncthreads();
            out[tid] = tile[tid];
        }
        """
        status = vortex_compile.check_oracle_verifiability(shared_cu)
        self.assertTrue(status["skipped"])
        self.assertFalse(status["ok"])
        self.assertEqual(status["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
