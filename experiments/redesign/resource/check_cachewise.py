"""Run two opposite-order tight pairs and the ample controls in the P3a entry point."""
from collections import defaultdict
import json
from pathlib import Path

from analyze import write_csv


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/diagnostic/cachewise"


def run_pairs():
    from replay import REDESIGN, run, torch, yaml

    torch.set_num_threads(1)
    profile = yaml.safe_load((REDESIGN / "configs/hardware/local_4070tis.yaml").read_text())
    profile["pilot_policies"] = ["Ours", "CacheWise"]
    OUT.mkdir(parents=True, exist_ok=True)
    source = (HERE / "results/calibration.json").read_bytes()
    cal = OUT / "calibration.json"
    cal.write_bytes(source)
    run(profile, REDESIGN / "data/lmcache.json.gz", Path(json.loads(source)["scratch"]), OUT, 2)
    # The input was reused, so exclude the duplicate from calibration_table's search.
    cal.replace(OUT / "storage_input.json")


def report():
    by_pair = defaultdict(dict)
    manifest = json.loads((OUT / "run_manifest.json").read_text())
    for line in (OUT / "runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["config_hash"] == manifest["config_hash"]
        pair = by_pair[row["pack"], row["tier"], row["repeat"]]
        assert row["status"] == "complete" and row["policy"] not in pair
        resume = [e for e in row["events"] if e["event"] == "resume"]
        assert len(resume) == 12 and sum(e["at"]-e["due"] for e in resume) == row["J_us"]
        assert row["read_pages"] == sum(d["pages"] for d in row["delivery_batches"])
        pair[row["policy"]] = row
    assert len(by_pair) == 8
    summary = []
    for (pack, tier, rep), pair in sorted(by_pair.items()):
        if tier == "tight":
            assert list(pair) == list(reversed(by_pair[pack, tier, 1-rep]))
        else:
            assert tier == "ample" and all(r["read_pages"] == 0 for r in pair.values())
        ours, base = pair["Ours"], pair["CacheWise"]
        assert all(ours[k] == base[k] for k in ("session_ids", "page_us", "capacity", "transition_index"))
        result = dict(pack=pack, tier=tier, repeat=rep, first=next(iter(pair)),
                      delta_us=ours["J_us"]-base["J_us"])
        for policy, r in pair.items():
            result.update({policy + "_" + k: r[k] for k in ("J_us", "read_pages", "overridden_pages")})
            result[policy + "_get_us"] = round(sum(b["get_us"] for b in r["delivery_batches"]), 3)
        summary.append(result)
    write_csv(OUT / "pairs.csv", summary)


if __name__ == "__main__":
    if not (OUT / "storage_input.json").exists():
        run_pairs()
    report()
