import random
import unittest

from run import paired_retention, decide, simulate, Turn, warm
from paper_policies import PaperState
from scheduling_variants import solve_with_prefixes, ImmediateCost, PrefixEvaluator


class ReplayTests(unittest.TestCase):
    def test_policy_version_and_controls(self):
        jobs=[(1,0,2,1),(1,0,4,4),(1,1,5,3),(1,1,6,1)]
        ours=decide('Ours',jobs,2,2)
        self.assertEqual(ours.order,solve_with_prefixes(jobs,2,2).order)
        self.assertNotEqual(ours.order,decide('E',jobs,2,2).order)
        self.assertEqual(decide('MDD-Exact',jobs,2,2).order,decide('MDD-Base',jobs,2,2).order)
        self.assertIs(ImmediateCost.choose_next,PrefixEvaluator.choose_next)
        self.assertIs(ImmediateCost.evaluate,PrefixEvaluator.evaluate)

    def test_triple_retry_after_release(self):
        seq=[[Turn(2,0,2,2)],[Turn(2,8,1,1)]]
        args=dict(traces=seq,capacity=2,delta=3,policy='TripleKV-Oracle',batch=2,
                  mode='soft',initial=[2,0],actions=True)
        old=simulate(**args)
        out=simulate(**args, profile='paired')
        self.assertEqual(old['J_us'],6)
        self.assertEqual(out['J_us'],0)
        self.assertTrue(any(e['event']=='read_denied' and e['at']==0 for e in out['events']))
        self.assertTrue(any(e['event']=='read_start' and e['at']==2 for e in out['events']))

    def test_timeout_is_a_clock_event(self):
        seq=[[Turn(1,2,1,1)],[Turn(1,5,1,1)]]
        out=simulate(seq,1,3,'TripleKV-Oracle',batch=1,initial=[1,0],mode='soft',
                     params={'protection_ttl_us':1},profile='paired',actions=True)
        started=[e for e in out['events'] if e['event']=='read_start']
        self.assertEqual((started[0]['i'], started[0]['at']),(1,1))
        rule=PaperState('TripleKV-Oracle',2,1,{'protection_ttl_us':15},paired=True)
        rule.read_started(0,4,20)
        rule.read_done(0,10)
        self.assertEqual(rule.triple.rank(0,11,0),(2,10))
        self.assertEqual(rule.triple.rank(0,19,0)[0],0)

    def test_fixed_order_uses_the_same_permutation(self):
        rng=random.Random(91027)
        for _ in range(300):
            count=rng.randrange(1,12)
            cap=rng.randrange(2,13)
            sizes=[rng.randint(1,cap) for _ in range(count)]
            hot=warm(sizes,cap)
            jobs=[(s,r,rng.randrange(20),rng.randrange(12)) for s,r in zip(sizes,hot)]
            order=list(range(count))
            rng.shuffle(order)
            result=paired_retention(jobs,cap,order,rng.randint(1,5))
            self.assertGreaterEqual(result['control_J_us'],result['exact_J_us'])


if __name__=='__main__':
    unittest.main()
