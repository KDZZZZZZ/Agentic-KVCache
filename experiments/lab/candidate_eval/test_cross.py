"""A candidate comparison must use the same run design and planner versions."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candidate_eval import cross  # noqa: E402


class Cohort(unittest.TestCase):
    def setUp(self):
        self.src = {name: {"planner": name} for name in cross.METHODS}
        self.rows = []
        for name, digest in self.src.items():
            code = dict(digest)
            if name == "TripleKV-Oracle":
                code["triple.py"] = "adapter"
            self.rows.append(dict(
                policy=name, dispatch="overlap-v1", initial="ready", pack="copilot-test1-64-x",
                concurrency="64", design_key="same", warm_sha256="warm", prior_lcp_sha256="lcp",
                token_lengths_sha256="tokens", gpu_pool_tokens="100", host_pool_tokens="200",
                storage_files="10", n_pages="10", warm_jobs="6", warm_missing="3",
                restores_measured="64", request_errors="0", p1_status="verified", p1_checked="1",
                planner_sha256=str(code)))

    def test_exclude_old_control_path(self):
        old = [dict(self.rows[0], dispatch="serial"), dict(self.rows[0], initial="poll")]
        self.assertEqual(set(cross.gpu_group(self.rows + old, 64, self.src)), set(self.src))

    def test_incomplete_or_duplicate(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaisesRegex(ValueError, "cohort"):
                cross.gpu_group(rows, 64, self.src)

    def test_mixed_inputs_or_versions(self):
        for key, value in (("warm_sha256", "drift"), ("p1_status", "unverified"),
                           ("restores_measured", "62"), ("planner_sha256", "{}")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cross.gpu_group([dict(self.rows[0], **{key: value}), *self.rows[1:]], 64, self.src)
