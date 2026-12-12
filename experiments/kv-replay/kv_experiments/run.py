"""CLI. Same problem JSON keys as the previous two-event scheduler."""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from page import exact, fixed, solve, lower_bound, replay

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--order', nargs='+', help='fix the order of use starts by job id')
    mode.add_argument('--exact', action='store_true', help='enumerate N! orders (tiny inputs only)')
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf8'), parse_float=Decimal)
    names = [str(j['id']) for j in data['jobs']]
    ids = {name: i for i, name in enumerate(names)}
    if len(ids) != len(names):
        parser.error('job IDs must be unique')
    jobs = [(j['pages'], j['resident_pages'], Fraction(j['need_time']), Fraction(j['use_time']))
            for j in data['jobs']]
    M, d = data['capacity_pages'], Fraction(data['page_read_time'])
    if args.order:
        if sorted(args.order) != sorted(names):
            parser.error('order must name every job exactly once')
        p = fixed(jobs, M, [ids[x] for x in args.order], d)
        mode = 'fixed use order, exact'
    elif args.exact:
        p = exact(jobs, M, d)
        mode = 'all orders, exact'
    else:
        p = solve(jobs, M, d)
        mode = 'free order, heuristic'
    cost, starts, finishes = replay(jobs, M, p.order, p.keep, d)
    def by_id(arr):
        return dict(zip(names, arr))
    result = dict(mode=mode, proposed_order=[names[i] for i in p.order],
                  L=p.L, U=p.U, K=p.K, keep=by_id(p.keep),
                  ordered_starts=by_id(p.starts), ordered_cost=p.cost,
                  stream_read_finishes=by_id(finishes), asap_starts=by_id(starts),
                  asap_cost=cost, free_order_lower_bound=lower_bound(jobs,M,d))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

if __name__=='__main__':
    main()
