"""Chain-minimality-driven refinement (CMD) of MORPH base plans.

For every graph and preference, rank incomplete chains by policy probability,
try the top-M chain insertions and feasibility-preserving node deletions, and
accept only strict Tchebycheff improvements for the specified number of rounds.
"""

import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from pymoo.indicators.hv import HV

import fast_eval
import problem  # noqa: F401
from chain_decoder import type_logits
from policy import MORPHPolicy as PSLPolicy, _chain_adjacency, das_dennis, move_to
from instances import load_instance

TYPES = ("target", "see", "command", "attack")


def all_chains(adj):
    see_of_target, cmd_of_see, att_of_cmd, target_of_att = adj
    out = []
    for t, sees in see_of_target.items():
        for s in sees:
            for c in cmd_of_see.get(s, ()):
                for a in att_of_cmd.get(c, ()):
                    if t in target_of_att.get(a, ()):
                        out.append((t, s, c, a))
    return out


def chain_prob(chain, probs):
    t, s, c, a = chain
    return float(probs["see"][s] * probs["command"][c] * probs["attack"][a])


def evaluate(data, device, actions, pref):
    """actions: list of 4 numpy 0/1 vectors -> (cost, objs)"""
    n = len(actions)
    from torch_geometric.data import Batch
    batch = Batch.from_data_list([data] * n).to(device)
    flat = [torch.as_tensor(np.concatenate([a[i] for a in actions]).reshape(-1),
                            dtype=torch.float32, device=device) for i in range(4)]
    pref_b = torch.tensor(np.tile(pref, (n, 1)), dtype=torch.float32, device=device)
    with torch.no_grad():
        out = problem.get_cost(batch, flat, pref_b, "tch")
    cost = out[0].cpu().numpy()
    objs = np.stack([out[1 + m].cpu().numpy() for m in range(3)], axis=1)
    ok = np.isfinite(cost) & (cost < 99.0) & np.all(np.isfinite(objs), axis=1)
    return cost, objs, ok


def refine_one(data, device, logits, adj, chains, base_act, pref, m, rounds, fast=None, vectorized=True):
    probs = {t: torch.softmax(logits[t][0], -1)[:, 1].cpu().numpy() for t in ("see", "command", "attack")}
    scored = sorted(((chain_prob(ch, probs), ch) for ch in chains), reverse=True)
    if fast is None:
        fast = fast_eval.FastEvaluator(data, device)
    act = [a.copy() for a in base_act]
    stats = {"evals": 0}
    cur_cost, cur_obj, ok = evaluate(data, device, [act], pref)
    stats["evals"] += 1
    if not ok[0]:
        return act, None, None
    cur_cost = float(cur_cost[0])
    cur_obj = cur_obj[0]
    added = removed = 0

    def screen(trials):
        if vectorized:
            selections = [[t[i] for t in trials] for i in range(4)]
            tch, objs, _ = fast.score(selections, pref)
        else:
            tch, objs, _ = evaluate(data, device, trials, pref)
        stats["evals"] += len(trials)
        return tch, objs

    def verify(trial):
        """Canonical cost of the candidate we intend to accept."""
        stats["evals"] += 1
        cost, objs, ok = evaluate(data, device, [trial], pref)
        return (float(cost[0]), objs[0]) if ok[0] else (np.inf, None)

    for _ in range(rounds):
        # ADD：top-m 未全选的链
        cands = []
        for p, ch in scored:
            t, s, c, a = ch
            if act[1][s] and act[2][c] and act[3][a]:
                continue
            trial = [x.copy() for x in act]
            trial[1][s] = 1
            trial[2][c] = 1
            trial[3][a] = 1
            cands.append((p, ch, trial))
            if len(cands) >= m:
                break
        if cands:
            cost, _ = screen([x[2] for x in cands])
            i = int(np.argmin(cost))
            if cost[i] < cur_cost - 1e-9:
                new_cost, new_obj = verify(cands[i][2])
                if new_cost < cur_cost - 1e-9:
                    act = cands[i][2]
                    cur_cost, cur_obj = new_cost, new_obj
                    added += 1
        # REMOVE：逐个试删已选节点
        trials, meta = [], []
        for k, t in ((1, "see"), (2, "command"), (3, "attack")):
            for idx in np.nonzero(act[k])[0]:
                trial = [x.copy() for x in act]
                trial[k][idx] = 0
                trials.append(trial)
                meta.append((k, idx))
        if trials:
            cost, _ = screen(trials)
            for i in np.argsort(cost):
                if cost[i] < cur_cost - 1e-9:
                    new_cost, new_obj = verify(trials[i])
                    if new_cost < cur_cost - 1e-9:
                        act = trials[i]
                        cur_cost, cur_obj = new_cost, new_obj
                        removed += 1
                    break
    return act, cur_obj, (added, removed, cur_cost, stats["evals"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None, required=True,
                    help="policy checkpoint written by train_morph.py")
    ap.add_argument("--size", type=int, default=50)
    ap.add_argument("--files", default="0")
    ap.add_argument("--reference-tag", default="morph_k8_seed1234",
                    help="subdirectory of --reference-root holding the base solutions")
    ap.add_argument("--reference-root", default="runs",
                    help="directory with <tag>/3objs/node-<size>/file-<i>-solutions.json")
    ap.add_argument("--data-root", default="../data/revision_20261010/main",
                    help="directory containing test_file_node<size>/test-<i>.pkl")
    ap.add_argument("--top-m", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="runs/cmd_refine_report.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--encoder-type", default="hgt", choices=["shared", "relational", "hgt"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--front-dir", default="",
                    help="when given, store the refined objective vector of every preference under this directory")
    ap.add_argument("--label", default="main",
                    help="subdirectory name used with --front-dir, e.g. the training seed")
    ap.add_argument("--log-extra", action="store_true",
                    help="also store per-preference action indices, canonical evaluator calls and "
                         "wall-clock seconds in the front file and the report")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy = PSLPolicy(3, args.hidden, args.heads, args.layers,
                       encoder_type=args.encoder_type, mask_mode="local").to(device)
    policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"])
    policy.eval()
    prefs = das_dennis(13, 3)
    ref = np.ones(3)
    report = {"checkpoint": args.checkpoint, "size": args.size, "top_m": args.top_m,
              "rounds": args.rounds, "results": {}}
    for f in [int(i) for i in args.files.split(",")]:
        rec = json.load(io.open(os.path.join(args.reference_root, args.reference_tag, "3objs",
                                             "node-%d" % args.size,
                                             "file-%d-solutions.json" % f), encoding="utf-8"))
        recs = [r for r in rec.get("records", rec.get("plans", [])) if r["valid"]]
        if len(recs) != prefs.shape[0]:
            raise ValueError("Expected %d valid per-preference plans, found %d"
                             % (prefs.shape[0], len(recs)))
        base_objs = np.array([r["objectives"] for r in recs], float)
        base_hv = HV(ref_point=ref).do(base_objs)
        data = move_to(load_instance("%s/test_file_node%d" % (args.data_root, args.size),
                                     args.size, f), device)
        adj = _chain_adjacency(data)
        chains = all_chains(adj)
        fast = fast_eval.FastEvaluator(data, device)
        cap = {"see": data.x_dict["see"].size(0), "command": data.x_dict["command"].size(0),
               "attack": data.x_dict["attack"].size(0), "target": data.x_dict["target"].size(0)}
        refined_objs, deltas, ops = [], [], []
        front_records = []
        evals_total = 0
        secs_total = 0.0
        for p in range(prefs.shape[0]):
            pref = prefs[p]
            raw = recs[p]["actions"]
            if isinstance(raw, dict):
                base_act = [np.asarray(raw[t], dtype=np.float32).reshape(-1) for t in TYPES]
            else:
                base_act = [np.asarray(x, dtype=np.float32).reshape(-1) for x in raw]
            base_act = [b[:cap[t]] if b.size >= cap[t] else np.pad(b, (0, cap[t] - b.size))
                        for t, b in zip(TYPES, base_act)]
            logits = type_logits(policy, data, torch.tensor(pref, dtype=torch.float32, device=device),
                                 device)
            _t0 = time.perf_counter()
            act, obj, info = refine_one(data, device, logits, adj, chains, base_act, pref,
                                        args.top_m, args.rounds, fast=fast)
            _secs = time.perf_counter() - _t0
            secs_total += _secs
            _evals = int(info[3]) if info else 0
            evals_total += _evals
            extra = {}
            if args.log_extra:
                extra = {"action": {t: [int(i) for i in np.nonzero(np.asarray(act[k]).reshape(-1))[0]]
                                    for k, t in enumerate(TYPES)},
                         "evals": _evals,
                         "seconds": round(float(_secs), 4)}
            if obj is None:
                refined_objs.append([np.nan] * 3)
                if args.front_dir:
                    row = {"preference": [float(v) for v in pref],
                           "objectives": None,
                           "valid": False}
                    row.update(extra)
                    front_records.append(row)
                continue
            refined_objs.append(obj)
            if args.front_dir:
                row = {"preference": [float(v) for v in pref],
                       "objectives": [float(v) for v in obj],
                       "valid": True}
                row.update(extra)
                front_records.append(row)
            deltas.append(float(base_objs[p].max() - obj.max()))
            ops.append(info)
        refined_objs = np.array(refined_objs, float)
        good = np.all(np.isfinite(refined_objs), axis=1)
        hv = HV(ref_point=ref).do(refined_objs[good])
        both = HV(ref_point=ref).do(np.vstack([base_objs, refined_objs[good]]))
        deltas = np.array(deltas)
        line = ("file-%d  base=%.4f  refined=%.4f  union=%.4f  delta_pp=%+.2f  improved=%d/%d  "
                "add=%.2f rem=%.2f  chains=%d"
                % (f, base_hv, hv, both, (hv - base_hv) * 100, int((deltas > 1e-9).sum()),
                   len(deltas), np.mean([o[0] for o in ops]), np.mean([o[1] for o in ops]),
                   len(chains)))
        print(line, flush=True)
        if args.front_dir:
            front_path = (Path(args.front_dir) / ("node-%d" % args.size) / args.label
                          / ("file-%d-front.jsonl" % f))
            front_path.parent.mkdir(parents=True, exist_ok=True)
            with io.open(front_path, "w", encoding="utf-8", newline="\n") as stream:
                for row in front_records:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print("wrote %s (%d rows)" % (front_path.as_posix(), len(front_records)), flush=True)
        report["results"]["file-%d" % f] = {
            "base_hv": float(base_hv), "refined_hv": float(hv), "union_hv": float(both),
            "delta_pp": float((hv - base_hv) * 100),
            "improved": int((deltas > 1e-9).sum()), "n": int(len(deltas)),
            "mean_added": float(np.mean([o[0] for o in ops])),
            "mean_removed": float(np.mean([o[1] for o in ops])),
            "chains_in_graph": len(chains),
            "tch_gain_mean": float(np.mean(deltas)), "tch_gain_median": float(np.median(deltas))}
        if args.log_extra:
            report["results"]["file-%d" % f]["evals_total"] = int(evals_total)
            report["results"]["file-%d" % f]["seconds_total"] = round(float(secs_total), 3)
    with io.open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
