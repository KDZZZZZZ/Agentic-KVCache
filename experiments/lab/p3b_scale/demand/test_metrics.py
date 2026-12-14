"""Audit a two-request wave with different tool gaps and a requeue."""
import unittest

from p3b_scale.demand import metrics


def fixture():
    identity = dict(run_id="ours", design_key="d", dispatch="demand-v4", n="2", policy="Ours")
    wave = dict(identity, sum_return_first_us="400000", sum_return_end_us="900000", plan_total_us="150",
                resumed_device_hit_tokens="10", resumed_host_hit_tokens="30", resumed_storage_hit_tokens="0")
    client = [dict(event="plan", duration_us=150)]
    events = []
    for i, (due, first, last) in enumerate(((100_000, 200_000, 500_000), (500_000, 800_000, 1_000_000))):
        anchor = 9_000_000
        client.extend([dict(event="tool_wait", sid=i, start_us=anchor, due_us=anchor + due),
                       dict(event="request", sid=i, rid=str(i), due_us=anchor + due, sent_us=anchor + due + 1000,
                            first_us=anchor + first, last_us=anchor + last, output_tokens=3 + i)])
        events.append(dict(identity, session=str(i), rid=str(i), due_us=str(due), sent_us=str(due + 1000),
                           return_first_us=str(first - due), return_end_us=str(last - due),
                           first_enqueue_us=str(due + 2000), first_admit_us=str(due + 4000),
                           gate_before_first_admit_us=str(due + 3500), admissions=str(1 + i),
                           last_admit_us=str(due + 4000 + i * 6000), after_ready_us=str((i + 1) * 500),
                           gate_blocked_us="900", queue_us="2000" if not i else ""))
    return wave, events, client


class MetricsTest(unittest.TestCase):
    def test_anchor_rates_and_quantiles(self):
        result = metrics.summarize(*fixture())
        self.assertEqual((result["sum_ttft_s"], result["sum_ttlt_s"], result["sum_jct_s"]), (0.4, 0.9, 1.5))
        self.assertEqual((result["wave_s"], result["req_per_s"], result["output_tokens_per_s"]), (1, 2, 7))
        self.assertFalse(any(k.startswith(("p50_", "p95_", "p99_", "mean_", "first_", "last_")) for k in result))
        self.assertEqual(result["sum_due_gate_ready_s"], 0.007)
        self.assertEqual(result["sum_due_first_admit_s"], 0.008)
        self.assertEqual(result["sum_gate_blocked_s"], 0.0018)
        self.assertEqual(result["host_share_of_reported_hits_pct"], 75)
        self.assertNotIn("sum_queue_s", result)

    def test_legacy_requeue_does_not_substitute_last_admission(self):
        wave, events, client = fixture()
        for event in events:
            del event["first_admit_us"], event["gate_before_first_admit_us"]
        result = metrics.summarize(wave, events, client)
        self.assertNotIn("sum_due_first_admit_s", result)
        self.assertNotIn("first_gate_ready_s", result)
        events[1].update(admissions="1", last_admit_us="504000", after_ready_us="500")
        self.assertEqual(metrics.summarize(wave, events, client)["sum_due_gate_ready_s"], 0.007)

    def test_stale_tables(self):
        wave, events, client = fixture()
        for wrong in (events[:1], [events[0], events[0]], [events[0], dict(events[1], design_key="stale")],
                      [events[0], dict(events[1], return_end_us="1")]):
            with self.assertRaises(ValueError):
                metrics.summarize(wave, wrong, client)

    def test_pair_direction_and_zero_reference(self):
        ours = dict(metrics.summarize(*fixture()), source="rust")
        ref = dict(ours, run_id="ref", policy="MDD-Base", wave_s=2, req_per_s=1, sum_ttft_s=0.8, sum_gate_blocked_s=0)
        pair = dict(run_id="ours", design_key="d", dispatch="demand-v4", n="2", policy="Ours",
                    control="MDD-Base", ref_run_id="ref", eligible="True", outputs_differ="1",
                    same_warm="True", same_lengths="True", same_lcp="True", same_pools="True", same_file_count="True",
                    sum_return_first_us="400000", sum_return_end_us="900000", sum_jct_us="1500000", wave_us="1000000",
                    ref_sum_return_first_us="800000", ref_sum_return_end_us="900000", ref_sum_jct_us="1500000",
                    ref_wave_us="2000000")
        waves = dict(ours=ours, ref=ref)
        result = metrics.compare(pair, waves)
        self.assertEqual(result["sum_ttft_s_gain_pct"], 50)
        self.assertFalse(any(k.startswith(("p50_", "p95_", "p99_", "mean_")) for k in result))
        self.assertEqual(result["req_per_s_gain_pct"], 100)
        self.assertNotIn("sum_gate_blocked_s_gain_pct", result)
        for changed in (dict(same_lengths="False"), dict(ref_wave_us="1000000")):
            with self.assertRaises(ValueError):
                metrics.compare(dict(pair, **changed), waves)
