import unittest

from adapter import completed_requests, placement, projected
from check_replay import MANIFEST, read_json, require_match


class AdapterTest(unittest.TestCase):
    def test_projected_receipt(self):
        wanted = projected(read_json(MANIFEST), "pp512")
        layers = "\n".join(f"load_tensors: layer {i} assigned to device MTL0, is_swa = 0"
                           for i in range(29))
        context = ("llama_kv_cache: MTL0 KV buffer size = 56.00 MiB\n"
                   "llama_kv_cache: size = 56.00 MiB, K (f16): 28.00 MiB, V (f16): 28.00 MiB\n"
                   "resolve_fused_ops: Flash Attention enabled\n")
        tokens = wanted["workloads"]["pp512"]["batches"][0]["tokens"]
        rows = ["context 512 512 512 4 4"]
        rows += [f'token {t["id"]} {t["position"]} 0 {int(t["logits"])}' for t in tokens]
        rows += ["batch 0 512", "done 0 100 7 8 16384 1048576 1000 1200 1 1 0 1 555"]
        [(settings, workload, metrics, environment)] = completed_requests("\n".join(rows))
        require_match(wanted["effective"], placement(layers, context), "effective")
        require_match(wanted["workloads"]["pp512"], workload, "pp512")
        require_match(wanted["control"]["workloads"]["pp512"], settings, "control")
        self.assertEqual(metrics["swap_after_pages"] - metrics["swap_before_pages"], 1)
        self.assertEqual(environment["process_id"], 555)
        self.assertFalse(environment["interrupted"])
        with self.assertRaisesRegex(ValueError, "output_device"):
            require_match(wanted["effective"], placement(layers.replace("28 assigned to device MTL0",
                          "28 assigned to device CPU"), context), "effective")
        with self.assertRaisesRegex(ValueError, "duplicate layer placement"):
            placement(layers + "\n" + layers, context)
        with self.assertRaisesRegex(ValueError, "incomplete request"):
            list(completed_requests("\n".join(rows[:-1])))


if __name__ == "__main__":
    unittest.main()
