import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from unified.audit import calibration as cal


class Calibration(unittest.TestCase):
    def test_native_service_ends_after_release_confirmation(self):
        rows = [dict(key="a", kind="admit", at=6), dict(key="b", kind="admit", at=9),
                dict(key="a", kind="release", at=11), dict(key="b", kind="released", at=13),
                dict(key="a", kind="released", at=18)]
        self.assertEqual(cal.service(rows, 2), 16)
        self.assertRaises(ValueError, cal.service, rows[:-1], 2)
        self.assertRaises(ValueError, cal.service, rows[::-1], 2)

    def test_windows_and_byte_accounting(self):
        backend = SimpleNamespace(last_io=(12, 18))
        with (patch.object(cal, "transfer") as transfer,
              patch.object(cal, "compare", side_effect=[1, 4, 16, 64]),
              patch.object(cal, "drain") as drain,
              patch.object(cal, "monotonic_ns", side_effect=[10000, 22000] * 4),
              patch.object(cal.disk, "proc_reads", side_effect=[0, 0, 9, 14, None, 0, 0, None])):
            rows = cal.measure(backend, None, {}, 1)
        self.assertEqual([c.args[3] for c in transfer.call_args_list], [1, 4, 16, 64])
        self.assertEqual(drain.call_count, 4)
        self.assertEqual([r["process_read_bytes"] for r in rows], [0, 5, None, None])
        for n, row in zip((1, 4, 16, 64), rows, strict=True):
            self.assertEqual(row["logical_read_bytes"], 1835008 * n)
            self.assertEqual(row["issue_to_ready_us"], 12)
            self.assertEqual(row["worker_us"], 6)

    def test_reject_short_publication(self):
        backend = SimpleNamespace(last_io=(12, 18))
        with (patch.object(cal, "transfer"), patch.object(cal, "compare", return_value=0),
              patch.object(cal, "monotonic_ns", side_effect=[10000, 22000])):
            self.assertRaisesRegex(ValueError, "short", cal.measure, backend, None, {}, 1)

    def test_preserve_existing_result_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertRaises(FileExistsError, cal.run, Path(tmp), Path(tmp), 1)
