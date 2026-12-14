"""Safety checks for source-aware reuse and frozen protocol separation."""

import tempfile
import unittest
from pathlib import Path

import bench
import engine as e
import matrix


def grid(*args):
    return bench.prepare(bench.parser().parse_args(list(args)))


class BenchTests(unittest.TestCase):
    def test_perturbed_prediction_does_not_reuse_an_oracle_run(self):
        prior = matrix.archived()
        tasks, _ = grid("--legacy-grid", "--methods", "Ours")
        spec, _, _ = next(iter(tasks.values()))
        self.assertIsNotNone(matrix.frozen_result(spec, prior))
        self.assertIsNone(matrix.frozen_result(dict(spec, prediction={"gap_pct": 25}), prior))

    def test_archive_grid_and_controls(self):
        prior = matrix.archived()
        for options, count in [(("core",), 1586), (("E", "MDD-Exact", "Ours", "--matched"), 366)]:
            tasks, skips = grid("--legacy-grid", "--methods", *options)
            self.assertEqual(len(skips), 10)
            self.assertEqual(len(tasks), count)
            self.assertTrue(all(matrix.frozen_result(s, prior) for s, _, _ in tasks.values()))
        for matched in ([], ["--matched"]):
            tasks, _ = grid("--methods", "MDD-Exact", "--data", "lmcache", "--pack", "test1", *matched)
            task = next(iter(tasks.values()))
            original = matrix.frozen_result(task[0], prior)
            actual = e.run(task)
            for k in e.METRICS:
                if k != "plan_cpu_ms":
                    self.assertEqual(original[k], actual[k])
            task[0]["sources"]["experiments/kv-replay/kv_experiments/simulator.py"] = "changed"
            self.assertIsNone(matrix.frozen_result(task[0], prior))

    def test_no_cross_protocol_hits(self):
        args = ["--data", "freeinference", "--pack", "test1", "--methods", "MDD-Exact"]
        versions = [
            next(iter(grid(*args, *extra)[0]))
            for extra in ([], ["--matched"], ["--batch", "1"], ["--turn", "1"], ["--turn", "2"])
        ]
        self.assertEqual(len(set(versions)), len(versions))
        for extra in (["--batch", "1"], ["--turn", "1"]):
            task = next(iter(grid(*args, *extra)[0].values()))
            self.assertIsNone(matrix.frozen_result(task[0], matrix.archived()))
        with self.assertRaises(ValueError):
            grid("--matched", "--methods", "MDD-Base")
        with self.assertRaises(ValueError):
            grid("--turn", "0", "1")
        with self.assertRaises(ValueError):
            grid("--pack", "cal")

    def test_new_dataset_and_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.json"
            mod = root / "Example.py"
            record = dict(n_pages=2, gap_us=0, u_hat_us=1, use_us=1)
            packs = {
                k: [dict(session_id=k + str(i), records=[record]) for i in range(3)]
                for k in ["cal", "test"]
            }
            data = dict(dataset="fixture", baseline_page_us=5, sets=packs)
            matrix.dump(source, data)
            code = "from policies import decide as choose\ndef decide(jobs, cap, delta):\n    return choose('E',jobs,cap,delta)\n"
            mod.write_text(code, encoding="utf8")
            args = ["--data", str(source), "--methods", "Ours", "--n", "3", "--plugin", str(mod)]
            tasks, _ = grid(*args)
            results = matrix.evaluate(tasks, root / "cache", 1)
            self.assertEqual(len(results), 2)
            self.assertEqual(matrix.evaluate(tasks, root / "cache", 1, dry=True), results)
            mod.write_text(code.replace("'E'", "'D'"), encoding="utf8")
            changed, _ = grid(*args)
            hits = matrix.evaluate(changed, root / "cache", 1, dry=True)
            self.assertEqual([tasks[k][0]["method"] for k in hits], ["Ours"])
            data["baseline_page_us"] = 6
            matrix.dump(source, data)
            self.assertFalse(set(tasks) & grid(*args)[0].keys())
            key = next(iter(results))
            file = root / "cache" / f"{key}.json"
            corrupted = matrix.read(file)
            corrupted["metrics"]["J_us"] += 1
            matrix.dump(file, corrupted)
            with self.assertRaises(ValueError):
                matrix.cached(file, key)

    def test_sample_limits_and_pairing(self):
        tasks, skips = grid("--data", "tracelab_xl", "--n", "1024", "128", "--turn", "1")
        self.assertEqual(len(tasks), 2)
        self.assertEqual(len(skips), 1)
        self.assertEqual(next(iter(tasks.values()))[0]["case"]["calibration"], "scaled")
        rows = [dict(dataset="x", method=n, condition="1", J_us=0) for n in ("A", "B")]
        self.assertEqual(next(bench.pairs(rows, "J_us"))["reduction_pct"], "")
        rows[0]["condition"] = "2"
        with self.assertRaises(ValueError):
            list(bench.pairs(rows, "J_us"))


if __name__ == "__main__":
    unittest.main()
