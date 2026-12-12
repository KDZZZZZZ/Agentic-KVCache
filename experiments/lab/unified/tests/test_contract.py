import unittest
from dataclasses import replace
from unified.core.state import RequestState, Snapshot, TierState
from unified.audit.parity import parity, validate
from unified.policies.lab import LabPolicy, project


class Contract(unittest.TestCase):
    def test_contract(self):
        s = Snapshot(50, 1, (RequestState("a", 5, 51, 12, 3, 2), RequestState("b", 4, 50, 33, 2)),
                     TierState(2, 2, 0, 2), TierState(6, 5, 0, 5), TierState(9, 9, 0, 0), 2, 4)
        self.assertEqual(project(s)[1:], ([(3, 1, 1, 12), (4, 2, 0, 33)], 4))
        self.assertEqual(s, Snapshot.decode(s.encode()))
        self.assertRaises(ValueError, validate, replace(s, host=replace(s.host, reserved=2)))
        p = LabPolicy("Ours").decide(s)
        self.assertRaises(ValueError, replace(p, snapshot_version=2).validate, s)
        row = dict(kind="decision", at=50, version=1, snapshot=s.encode(), plan=p.encode())
        self.assertEqual(parity([row], LabPolicy("Ours")), 1)
        row["plan"]["delays"]["a"] += 1
        self.assertRaises(ValueError, parity, [row], LabPolicy("Ours"))
