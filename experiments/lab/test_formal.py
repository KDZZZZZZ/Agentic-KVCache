import random
import unittest
from unittest.mock import patch

import engine as e
import fast_mia
import formal
import matrix
from paper_policies import PaperState


class Tests(unittest.TestCase):
    def test_mia(self):
        rng = random.Random(1729)
        for k in range(4000):
            size = rng.randint(2, 90)
            now = 10**6
            n = [rng.randint(1, 500) for _ in range(size)]
            h = [rng.randint(0, v) for v in n]
            lru = [v for v in range(1, size) if h[v]]
            rng.shuffle(lru)
            due = [rng.randint(0, now if k % 3 == 0 else 3 * now) for _ in n]
            scorer = PaperState("MIA-style", size, rng.choice([500, 8796, 100, 17592]), paired=True)
            scorer.protected_until = [rng.randint(0, 2 * now) for _ in n]
            args = (0, rng.choice([0, 1, 16, 50, 800]), lru, dict(enumerate(h)), n, h, due, now, 16)
            self.assertEqual(scorer.mia(*args), fast_mia.quick(scorer, *args))

    def test_mia_full_log(self):
        for s in ["copilot", "freeinference_xl", "tracelab_xl"]:
            doc, packs = e.cpu.load_dataset(matrix.resolve(s))
            cap = round(e.cpu.calibrated_capacity(packs["cal"], 8) * 0.5)
            seq = packs["test1"][:8]

            def simulate():
                return e.simulator.simulate(
                    seq,
                    cap,
                    doc["baseline_page_us"],
                    "MIA-style",
                    batch=16,
                    mode="soft",
                    profile="paired",
                    actions=True,
                )

            original = simulate()
            with patch.object(PaperState, "mia", fast_mia.quick):
                fast = simulate()
            self.assertEqual(original["events"], fast["events"])
            self.assertEqual(original["J_us"], fast["J_us"])

    def test_controls(self):
        rng = random.Random(735)
        for name, base in [("Marginal+guard", "Marginal"), ("E+guard", "E"), ("NoReturnGuard", "Ours")]:
            path = formal.plans([name])[name]
            mod = e.plugin(path, e.sha(path))
            for _ in range(50):
                seq = tuple(
                    (rng.randint(4, 12), rng.randint(0, 3), rng.randrange(50), rng.randrange(10))
                    for _ in range(6)
                )
                chosen = mod.decide(seq, 20, 3)
                due = sorted(range(len(seq)), key=lambda i: seq[i][2])
                fixed = e.page.fixed(seq, 20, due, 3)
                if name == "NoReturnGuard":
                    plan = chosen
                    if fixed.cost < e.page.fixed(seq, 20, chosen.order, 3).cost or not fixed.cost:
                        plan = e.methods.policies.Decision(fixed.order, fixed.keep, (0,) * 6)
                    self.assertEqual(plan, e.methods.decide("Ours", seq, 20, 3))
                else:
                    reference = e.methods.decide(base, seq, 20, 3)
                    if fixed.cost < e.page.fixed(seq, 20, reference.order, 3).cost or not fixed.cost:
                        reference = e.methods.policies.Decision(fixed.order, fixed.keep, (0,) * 6)
                    self.assertEqual(chosen, reference)


if __name__ == "__main__":
    unittest.main()
