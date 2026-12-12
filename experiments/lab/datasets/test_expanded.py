"""Check the replay packs without needing the large source files."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REDESIGN = HERE.parents[1] / 'redesign'
sys.path.insert(0, str(REDESIGN / 'cpu'))
from run import load_dataset  # noqa: E402


class ExpandedTests(unittest.TestCase):
    def test_frozen_packs(self):
        for name, label, size in [('tracelab', 'TraceLabXL', 803),
                                  ('freeinference', 'FreeInferenceXL', 612)]:
            with self.subTest(name=name):
                path = HERE / f'{name}_xl.json.gz'
                parent = REDESIGN / 'data' / f'{name}.json.gz'
                manifest = json.loads((HERE / f'{name}_xl.manifest.json').read_text())
                doc, packs = load_dataset(path)
                with gzip.open(parent, 'rt', encoding='utf-8') as src:
                    base = json.load(src)
                self.assertEqual(manifest.pop('file_sha256'), hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(manifest, {k: v for k, v in doc.items() if k != 'sets'})
                self.assertEqual(doc['parent_sha256'], hashlib.sha256(parent.read_bytes()).hexdigest())
                self.assertEqual(doc['dataset'], label)
                self.assertEqual(doc['hashes'], base['hashes'])
                self.assertEqual(doc['sets']['cal'], base['sets']['cal'])
                self.assertEqual(doc['u_hat_by_bucket'], base['u_hat_by_bucket'])
                self.assertEqual({k: len(v) for k, v in packs.items()}, dict(cal=64, test1=size))
                test = {s['session_id']: s for s in doc['sets']['test1']}
                self.assertEqual(len(test), size)
                seed, salt = doc['split_seed'], doc['test_order_salt']
                expected = sorted(test, key=lambda sid: hashlib.sha256(f'{seed}/{salt}/{sid}'.encode()).digest())
                self.assertEqual(list(test), expected)
                if name == 'tracelab':
                    self.assertEqual(doc['developer_counts'], dict(cal=7, test1=31))
                    self.assertEqual(doc['calibration_developer_sessions_excluded'], doc['eligible'] - size)
                else:
                    self.assertEqual(doc['eligible'], size + 64)
                for split in ('test1', 'test2'):
                    for s in base['sets'][split]:
                        self.assertEqual(test[s['session_id']], s)
                self.assertEqual(doc['original_test_sessions_reused'], 128)
                for s in test.values():
                    self.assertEqual(len(s['records']), 6)
                    for r in s['records']:
                        bucket = str(sum(r['n_pages'] > cutoff for cutoff in (96, 192)))
                        self.assertEqual(r['u_hat_us'], base['u_hat_by_bucket'][bucket])


if __name__ == '__main__':
    unittest.main()
