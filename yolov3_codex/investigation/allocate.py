"""Exact multiple-choice sensitivity/cost allocation on an explicitly measured surrogate table.

Stock DPUCVDX8G execution is INT8: bit_width != 8 options are rejected. This does not
magically make stock Vitis AI support INT4/INT16. A useful table can instead encode
which layer groups receive additional QAT recovery effort, with fixed INT8 export.
"""
import argparse
from common import read, save


def solve(groups, budget):
    states = {0: (0.0, [])}
    for group in groups:
        candidates = [o for o in group["options"] if o.get("bit_width", 8) == 8]
        if not candidates:
            raise ValueError("no stock-DPU INT8 option in " + group["name"])
        next_states = {}
        for spent, (loss, chosen) in states.items():
            for option in candidates:
                cost = option["cost_units"]
                if not isinstance(cost, int) or cost < 0:
                    raise ValueError("cost_units must be nonnegative integers")
                total = spent + cost
                if total > budget:
                    continue
                candidate = (loss + option["estimated_loss"], chosen + [{"group": group["name"], "option": option}])
                if total not in next_states or candidate[0] < next_states[total][0]:
                    next_states[total] = candidate
        if not next_states:
            raise ValueError("infeasible allocation")
        states = next_states
    spent, (loss, chosen) = min(states.items(), key=lambda item: item[1][0])
    return {"cost_units": spent, "surrogate_loss": loss, "choices": chosen,
        "scope": "exact for supplied additive surrogate; compiler constraints, residual coupling, peak liveness and real mAP must still be verified"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    save(a.out, solve(read(a.table), a.budget))


if __name__ == "__main__":
    main()
