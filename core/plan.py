"""Plan with a trained MORPH policy on a frozen instance.

For every preference in a Das-Dennis grid the policy is sampled ``--samples``
times (best-of-K, K = ``--samples``). Zero-chain plans are repaired by minimum
closed-loop completion, and all repaired plans are re-evaluated before selection.
Optional resampling is available for ablation studies but is disabled by default.
The output contains per-preference actions, objectives and the Pareto front HV
with respect to the reference point (1, 1, ..., 1).

Example
-------
python plan.py --checkpoint runs/morph_20261130T215143/epoch-0.pt \\
    --data ../data/revision_20261010/main/test_file_node50/test-0.pkl \\
    --objectives 3 --samples 8 --encoder-type hgt
"""
import argparse

import numpy as np
import torch
from torch_geometric.data import Batch

import problem
from policy import (MORPHPolicy, _chain_adjacency, _has_chain,
                    _minimal_chain_additions, das_dennis)
from instances import safe_write_json, validated_path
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
    ap.add_argument("--resample-rounds", type=int, default=0,
                    help="optional resampling after closed-loop completion")
    ap.add_argument("--no-completion", action="store_true",
                    help="disable minimum closed-loop completion for ablations")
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
        result, _, actions, logits = model(batch, pref_batch, return_logits=True)
    costs = np.asarray(result[0].cpu(), dtype=float)
    objs = np.stack([np.asarray(result[1 + m].cpu(), dtype=float)
                     for m in range(args.objectives)], axis=1)
    sizes = [len(graph[t].x) for t in ("target", "see", "command", "attack")]
    actions = [a.detach().cpu().reshape(total, n).clone() for a, n in zip(actions, sizes)]

    completion_fixed = 0
    if not args.no_completion:
        adj = _chain_adjacency(graph)
        prob = {t: torch.softmax(logits[t], dim=-1)[:, 1].detach().cpu().numpy().reshape(total, -1)
                for t in ("see", "command", "attack")}
        for row in range(total):
            see_sel = actions[1][row].numpy() > 0
            cmd_sel = actions[2][row].numpy() > 0
            att_sel = actions[3][row].numpy() > 0
            if _has_chain(see_sel, cmd_sel, att_sel, adj):
                continue
            pick = _minimal_chain_additions(
                see_sel, cmd_sel, att_sel, adj,
                {t: values[row] for t, values in prob.items()})
            if pick is None:
                continue
            s, c, a = pick
            actions[1][row, s] = 1
            actions[2][row, c] = 1
            actions[3][row, a] = 1
            completion_fixed += 1
        if completion_fixed:
            flat = [a.reshape(-1).to(device) for a in actions]
            repaired = problem.get_cost(batch, flat, pref_batch, "tch")
            costs = np.asarray(repaired[0].cpu(), dtype=float)
            objs = np.stack([np.asarray(repaired[1 + m].cpu(), dtype=float)
                             for m in range(args.objectives)], axis=1)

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
    actions = [a.reshape(n_pref, args.samples, -1) for a in actions]

    plans = []
    for i in range(n_pref):
        best = int(np.argmin(np.where(valid[i], costs[i], np.inf)))
        is_valid = bool(valid[i, best])
        record = {
            "preference": prefs[i].tolist(),
            "objectives": objs[i, best].tolist() if is_valid else None,
            "tchebycheff": float(costs[i, best]) if is_valid else None,
            "valid": is_valid,
            "actions": ({t: a[i, best].numpy().astype(int).tolist()
                         for t, a in zip(("target", "see", "command", "attack"), actions)}
                        if is_valid else None),
        }
        plans.append(record)

    points = np.array([p["objectives"] for p in plans if p["valid"]], dtype=float)
    if not len(points):
        points = np.zeros((0, args.objectives))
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
        "samples_per_preference": int(args.samples),
        "closed_loop_completion": not args.no_completion,
        "completion_fixed": int(completion_fixed),
        "resample_rounds": int(args.resample_rounds),
        "valid_plans": sum(p["valid"] for p in plans),
        "front_size": int(len(front)),
        "hypervolume": hv,
        "reference_point": ref.tolist(),
        "plans": plans,
    }
    print("valid plans %d/%d | front %d | HV %.4f | completion %d"
          % (summary["valid_plans"], n_pref, len(front), hv, completion_fixed))
    if args.out:
        target = safe_write_json(args.out, summary)
        print("wrote", target)


if __name__ == "__main__":
    main()
