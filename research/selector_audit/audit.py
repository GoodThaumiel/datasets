"""CPU-only cross-check for one fixed-Y block8 population. Python 3.10+."""

import argparse
import json
from collections import Counter

WIDTH = 7
K = 16
METRICS = (
    "reached",
    "reject",
    "hit",
    "rank_known",
    "r1",
    "r2",
    "r4",
    "r8",
    "r16",
    "kept",
    "rescue",
    "break_top1",
    "wrong_in_set",
    "miss",
    "unknown",
)


def check_id(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer token ID")


def inspect_block(block):
    """Each slot must include Y and the actual selection. No short-block padding."""
    slots = block["slots"]
    horizon = block["horizon"]
    if type(horizon) is not int or not 1 <= len(slots) <= horizon <= WIDTH:
        raise ValueError("invalid fixed-Y horizon")
    reached = []
    stopped = False
    for j, slot in enumerate(slots):
        if slot["j"] != j + 1:
            raise ValueError("noncontiguous slots")
        y, picked = slot["y"], slot["picked"]
        check_id(y)
        check_id(picked)
        ids = slot.get("ids")
        rank = None
        if ids is not None:
            for token in ids:
                check_id(token)
            if len(ids) != K or len(set(ids)) != K or picked not in ids:
                raise ValueError(
                    "need 16 distinct ordered candidates including selection"
                )
            rank = ids.index(y) + 1 if y in ids else K + 1
        if stopped:
            continue
        hit = y == picked
        row = Counter(reached=1, hit=int(hit), reject=int(not hit))
        if rank is None:
            row["unknown"] = 1
        else:
            row["rank_known"] = 1
            for k in (1, 2, 4, 8, 16):
                row[f"r{k}"] = int(rank <= k)
            if hit:
                row["kept" if rank == 1 else "rescue"] = 1
            elif rank == 1:
                row["break_top1"] = 1
            else:
                row["miss" if rank > K else "wrong_in_set"] = 1
        reached.append(row)
        stopped = not hit
    if not stopped and len(slots) < horizon:
        raise ValueError("trace truncated before first rejection or true end")
    out = {"selector": len(reached) - int(stopped)}
    # Only compare prefix lengths on anchors with complete, ordered lists.
    if len(slots) == horizon and all(s.get("ids") is not None for s in slots):
        for k in (1, 2, 4, 8, 16):
            out[f"oracle{k}"] = next(
                (i for i, s in enumerate(slots) if s["y"] not in s["ids"][:k]), horizon
            )
        if out["selector"] > out["oracle16"]:
            raise ValueError("selector exceeds candidate-list ceiling")
    return reached, out


def summarize(rows):
    counts = [Counter() for _ in range(WIDTH)]
    totals = Counter()
    prefixes = Counter()
    seen = set()
    for block in rows:
        key = (block["call"], block["anchor"])
        if (
            not isinstance(key[0], str)
            or not key[0]
            or type(key[1]) is not int
            or key[1] < 0
            or key in seen
        ):
            raise ValueError("bad or duplicate call/anchor")
        seen.add(key)
        reached, out = inspect_block(block)
        for j, row in enumerate(reached):
            counts[j].update(row)
            totals.update(row)
        if "oracle16" in out:
            prefixes.update(out)
            prefixes["blocks"] += 1
    if not seen:
        raise ValueError("no eligible blocks")

    def metrics(c):
        if (
            c["reached"] != c["hit"] + c["reject"]
            or c["reached"] != c["rank_known"] + c["unknown"]
            or c["r1"] != c["kept"] + c["break_top1"]
            or c["rank_known"] != c["r16"] + c["miss"]
            or c["r16"] != c["kept"] + c["rescue"] + c["break_top1"] + c["wrong_in_set"]
        ):
            raise ValueError("nonclosing denominators")
        return {
            **{key: c[key] for key in METRICS},
            "conditional_reject": c["reject"] / c["reached"] if c["reached"] else None,
            "net_known": c["rescue"] - c["break_top1"] if c["rank_known"] else None,
        }

    by_slot = []
    for j, c in enumerate(counts):
        entry = metrics(c)
        if j < WIDTH - 1:
            entry["end_after_hit"] = c["hit"] - counts[j + 1]["reached"]
            if entry["end_after_hit"] < 0:
                raise ValueError("unreachable slot")
        by_slot.append(entry)
    return {
        "blocks": len(seen),
        "totals": metrics(totals),
        "slots": by_slot,
        "complete_common_anchor_count": prefixes["blocks"],
        "prefix_match_sums": {k: v for k, v in prefixes.items() if k != "blocks"},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "blocks", help="one normalized JSON block per line, one population"
    )
    with open(cli.parse_args().blocks, encoding="utf8") as f:
        print(
            json.dumps(summarize(json.loads(s) for s in f), indent=2, allow_nan=False)
        )
