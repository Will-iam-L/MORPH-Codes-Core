"""Plan with a trained MORPH policy on a frozen instance.

For every preference in a Das-Dennis grid the policy is sampled ``--samples``
times (best-of-K, K = ``--samples``), infeasible plans are re-sampled a bounded
number of times, and the plans are scored with the canonical evaluator from
``problem.get_cost`` (Tchebycheff aggregation plus the individual objectives).
The output is a JSON file with the Pareto set of the instance plus its
hypervolume w.r.t. the reference point (1, 1, ..., 1).

Example
-------
python plan.py --checkpoint runs/morph_20261130T215143/epoch-0.pt \\
    --data test_data/revision_20261010/main/test_file_node50/test-0.pkl \\
    --objectives 3 --samples 8 --encoder-type hgt
"""
import argparse
import json

import numpy as np
import torch
from torch_geometric.data import Batch

import problem
from policy import MORPHPolicy, das_dennis
from instances import validated_path
from utils import move_to


def nondominated(points):
    keep = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if not np.all(np.isfinite(p)):
            keep[i] = False
            continue
        dominated = np.all(points <= p, axis=1) & np.any(points < p, axis=1)
        keep[i] = not bool(np.any(dominated))
    return points[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, help="pickled HeteroData instance")
    ap.add_argument("--objectives", type=int, default=3, choices=(3, 5))
    ap.add_argument("--samples", type=int, default=8, help="rollouts per preference (K)")
    ap.add_argument("--partitions", type=int, default=13,
                    help="Das-Dennis partitions; 13 gives 105 preferences at M=3")
    ap.add_argument("--resample-rounds", type=int, default=5)
    ap.add_argument("--encoder-type", default="hgt", choices=("shared", "relational", "hgt"))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available()
                          else (args.device if args.device != "auto" else "cpu"))

    state = torch.load(validated_path(args.checkpoint), map_location="cpu")
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    # The critic is only an auxiliary head of the trainer; rebuild it when the
    # checkpoint carries one so that loading stays strict.
    use_critic = any(k.startswith("value_fc") for k in weights)
    model = MORPHPolicy(args.objectives, args.hidden, args.heads, args.layers,
                        encoder_type=args.encoder_type, mask_mode="local",
                        use_critic=use_critic).to(device)
    model.load_state_dict(weights)
    model.eval()

    from pickle import load as pickle_load
    with open(validated_path(args.data), "rb") as stream:
        graph = pickle_load(stream)
    graph = move_to(graph, device)

    prefs = torch.tensor(das_dennis(args.partitions, args.objectives), dtype=torch.float32)
    n_pref = prefs.shape[0]
    total = n_pref * args.samples
    batch = Batch.from_data_list([graph] * total)
    pref_batch = prefs.repeat_interleave(args.samples, dim=0).to(device)

    with torch.no_grad():
        result, _, actions = model(batch, pref_batch)
    costs = np.asarray(result[0].cpu(), dtype=float)
    objs = np.stack([np.asarray(result[1 + m].cpu(), dtype=float)
                     for m in range(args.objectives)], axis=1)
    sizes = [len(graph[t].x) for t in ("target", "see", "command", "attack")]
    actions = [a.detach().cpu().reshape(n_pref, args.samples, -1) for a in actions]

    for _ in range(args.resample_rounds):
        bad = np.where((~np.isfinite(costs)) | (costs >= 99.0) |
                       (~np.all(np.isfinite(objs), axis=1)))[0]
        if len(bad) == 0:
            break
        sub = Batch.from_data_list([graph] * len(bad))
        with torch.no_grad():
            r2, _, new_actions = model(move_to(sub, device), pref_batch[bad])
        for t, n in enumerate(sizes):
            actions[t].reshape(total, n)[bad] = new_actions[t].detach().cpu().reshape(len(bad), n)
        costs[bad] = np.asarray(r2[0].cpu(), dtype=float)
        objs[bad] = np.stack([np.asarray(r2[1 + m].cpu(), dtype=float)
                              for m in range(args.objectives)], axis=1)

    valid = np.isfinite(costs) & (costs < 99.0) & np.all(np.isfinite(objs), axis=1)
    costs = costs.reshape(n_pref, args.samples)
    objs = objs.reshape(n_pref, args.samples, args.objectives)
    valid = valid.reshape(n_pref, args.samples)

    plans, selected = [], []
    for i in range(n_pref):
        if not valid[i].any():
            continue
        best = int(np.argmin(np.where(valid[i], costs[i], np.inf)))
        selected.append((i, best))
        plans.append({
            "preference": prefs[i].tolist(),
            "objectives": objs[i, best].tolist(),
            "tchebycheff": float(costs[i, best]),
            "valid": True,
        })

    points = np.array([p["objectives"] for p in plans], dtype=float) if plans else np.zeros((0, args.objectives))
    front = nondominated(points) if len(points) else points
    ref = np.ones(args.objectives)
    if len(front):
        from pymoo.indicators.hv import HV
        hv = float(HV(ref_point=ref).do(front))
    else:
        hv = 0.0

    summary = {
        "instance": args.data,
        "objectives": args.objectives,
        "preferences": int(n_pref),
        "samples_per_preference": args.samples,
        "valid_plans": len(plans),
        "front_size": int(len(front)),
        "hypervolume": hv,
        "reference_point": ref.tolist(),
        "plans": plans,
    }
    print("valid plans %d/%d | front %d | HV %.4f"
          % (len(plans), n_pref, len(front), hv))
    if args.out:
        target = validated_path(args.out)
        with open(target, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        print("wrote", target)


if __name__ == "__main__":
    main()
