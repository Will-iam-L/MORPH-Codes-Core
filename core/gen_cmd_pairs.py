"""生成 CMD 蒸馏数据：对每个 (图, 偏好) 记录基础解、节点级特征与 CMD 的保留/删除标签。

特征（每类型每个节点）：编码器嵌入 64 + logit margin + 是否选中 + 类型 onehot(4) + 偏好(3)
+ 该节点所在链数 log1p + 完全闭环链数 log1p + 选中前驱数 + 选中后继数 + 度数。
标签：选中且 CMD 后仍选中 = 1，选中但被删 = 0（只对选中节点训练）。
"""

import argparse
import io
import json

import numpy as np
import torch

import problem  # noqa: F401
from refine_chain import all_chains, evaluate, refine_one
from policy import MORPHPolicy as PSLPolicy, _chain_adjacency, das_dennis, move_to
from chain_decoder import type_logits
from instances import load_instance

TYPES = ("target", "see", "command", "attack")
REF = np.ones(3)


def adj_matrices(data):
    def pairs(a, b):
        return data[(a, "to", b)].edge_index.cpu().numpy()

    n = {t: data.x_dict[t].size(0) for t in TYPES}
    A = {}
    for key, (a, b), (na, nb) in (("ts", ("target", "see"), ("target", "see")),
                                  ("sc", ("see", "command"), ("see", "command")),
                                  ("ca", ("command", "attack"), ("command", "attack")),
                                  ("at", ("attack", "target"), ("attack", "target"))):
        e = pairs(a, b)
        m = np.zeros((n[na], n[nb]), np.float32)
        m[e[0], e[1]] = 1.0
        A[key] = m
    return A, n


def chain_counts(A, sel):
    """返回每类型的 (链总数, 完全闭环链数, 选中前驱, 选中后继)。"""
    st, ss, sc_, sa = (sel["target"], sel["see"], sel["command"], sel["attack"])
    U = A["ts"] * st[:, None]
    V = A["sc"] * ss[:, None]
    W = A["ca"] * sc_[:, None]
    Z = A["at"] * sa[:, None]
    M = Z.T @ W.T                       # (nT, nC): target t <- a <- c
    P = U @ V                           # (nT, nC)
    # 完全闭环链数（三类中间节点 + 目标）
    tot = {"see": (U.T * (V @ M.T)).sum(1),
           "command": (P * (W @ Z).T).sum(0),
           "attack": (W.T * (Z @ P)).sum(1),
           "target": (Z.T * (U @ V @ W)).sum(1)}
    ones = {t: np.ones_like(sel[t]) for t in TYPES}
    st, ss, sc_, sa = (ones["target"], ones["see"], ones["command"], ones["attack"])
    Ua = A["ts"] * st[:, None]
    Va = A["sc"] * ss[:, None]
    Wa = A["ca"] * sc_[:, None]
    Za = A["at"] * sa[:, None]
    Ma = Za.T @ Wa.T
    Pa = Ua @ Va
    allc = {"see": (Ua.T * (Va @ Ma.T)).sum(1),
            "command": (Pa * (Wa @ Za).T).sum(0),
            "attack": (Wa.T * (Za @ Pa)).sum(1),
            "target": (Za.T * (Ua @ Va @ Wa)).sum(1)}
    sin = {"target": Z.sum(0), "see": U.sum(0), "command": V.sum(0), "attack": W.sum(0)}
    sout = {"target": U.sum(1), "see": V.sum(1), "command": W.sum(1), "attack": Z.sum(1)}
    deg = {"target": A["ts"].sum(1), "see": A["ts"].sum(0) + A["sc"].sum(1),
           "command": A["sc"].sum(0) + A["ca"].sum(1), "attack": A["ca"].sum(0) + A["at"].sum(1)}
    return {t: (allc[t], tot[t], sin[t], sout[t], deg[t]) for t in TYPES}


def chain_structure(A, sel):
    """每个节点的链结构性特征：占链比例、唯一性、同类冗余、互补链数。"""
    U = A["ts"] * sel["target"][:, None]
    V = A["sc"] * sel["see"][:, None]
    W = A["ca"] * sel["command"][:, None]
    Z = A["at"] * sel["attack"][:, None]
    P = U @ V                      # (nT, nC)
    Q = W @ Z                      # (nC, nT)
    R = P * Q.T                    # (nT, nC) 每 (t,c) 的配置数
    total = float(R.sum())
    cnt = {"see": (U.T * (V @ Q)).sum(1),
           "command": (P * (W @ Z).T).sum(0),
           "attack": (W.T * (Z @ P)).sum(1),
           "target": (Z.T * (U @ V @ W)).sum(1)}
    # 同类冗余：与该节点共享同一前驱/后继的同类节点数（按该节点所连的邻居加权）
    red = {"see": U.T @ np.maximum(U.sum(1) - 1.0, 0.0),
           "command": V.T @ np.maximum(V.sum(1) - 1.0, 0.0),
           "attack": W.T @ np.maximum(W.sum(1) - 1.0, 0.0)}
    red["target"] = np.zeros_like(sel["target"])

    out = {}
    tot = {"see": cnt["see"], "command": cnt["command"], "attack": cnt["attack"],
           "target": cnt["target"]}
    for t in TYPES:
        c = tot[t]
        ratio = np.log1p(c) / max(np.log1p(total), 1e-6)
        comp = np.log1p(np.maximum(total - c, 0.0)) / 5.0
        uniqf = (c <= 1.0).astype(np.float32)
        out[t] = (ratio, comp, uniqf, np.log1p(red[t]) / 3.0)
    return out


def node_features(emb, logits, sel, pref, cc, n, cs=None):
    rows = []
    y = []
    for ti, t in enumerate(TYPES):
        idx = np.nonzero(sel[t] > 0)[0]
        if idx.size == 0:
            continue
        e = emb[t][idx]
        margin = (logits[t][idx, 1] - logits[t][idx, 0])[:, None]
        oh = np.zeros((idx.size, 4), np.float32)
        oh[:, ti] = 1.0
        pf = np.tile(np.asarray(pref, np.float32)[None], (idx.size, 1))
        allc, tot, sin, sout, deg = cc[t]
        parts = [e, margin, np.ones((idx.size, 1), np.float32), oh, pf,
                 np.log1p(allc[idx])[:, None] / 5.0, np.log1p(tot[idx])[:, None] / 5.0,
                 sin[idx][:, None], sout[idx][:, None], deg[idx][:, None]]
        if cs is not None:
            parts.append(np.stack([cs[t][k][idx] for k in range(4)], axis=1).astype(np.float32))
        feats = np.concatenate(parts, axis=1).astype(np.float32)
        rows.append((t, idx, feats))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None, required=True,
                    help="policy checkpoint written by train_morph.py")
    ap.add_argument("--encoder-type", default="hgt")
    ap.add_argument("--sizes", default="50,100")
    ap.add_argument("--files", default="0,1,2,3,4")
    ap.add_argument("--reference-root", default="runs")
    ap.add_argument("--tags", default="50:morph_k8_seed1234,100:morph_k8_seed1234")
    ap.add_argument("--data-root", default="../data/revision_20261010/main")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--top-m", type=int, default=40)
    ap.add_argument("--out", default="runs/cmd_pairs.npz")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tag = {}
    for item in args.tags.split(","):
        k, v = item.split(":")
        tag[int(k)] = v
    policy = PSLPolicy(3, 64, 8, 2, encoder_type=args.encoder_type, mask_mode="local").to(device)
    policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"])
    policy.eval()
    prefs = das_dennis(13, 3)

    X_all, y_all, g_all = [], [], []
    stats = {"records": 0, "selected": 0, "dropped": 0}
    for size in [int(s) for s in args.sizes.split(",")]:
        for f in [int(i) for i in args.files.split(",")]:
            rec = json.load(io.open(os.path.join(args.reference_root, tag[size], "3objs",
                                                 "node-%d" % size,
                                                 "file-%d-solutions.json" % f), encoding="utf-8"))
            recs = [r for r in rec.get("records", rec.get("plans", [])) if r["valid"]]
            if len(recs) != prefs.shape[0]:
                print("skip node-%d file-%d: %d valid records" % (size, f, len(recs)), flush=True)
                continue
            data = move_to(load_instance("%s/test_file_node%d" % (args.data_root, size), size, f),
                           device)
            A, n = adj_matrices(data)
            adj = _chain_adjacency(data)
            chains = all_chains(adj)
            with torch.no_grad():
                emb_t = policy.encode(data.x_dict, data.edge_index_dict)
            emb = {t: emb_t[t].cpu().numpy().astype(np.float32) for t in TYPES}
            for p in range(prefs.shape[0]):
                pref = prefs[p]
                raw = recs[p]["actions"]
                base = [np.asarray(raw[t], np.float32).reshape(-1) for t in TYPES] \
                    if isinstance(raw, dict) else [np.asarray(x, np.float32).reshape(-1) for x in raw]
                base = [b[:n[t]] if b.size >= n[t] else np.pad(b, (0, n[t] - b.size))
                        for t, b in zip(TYPES, base)]
                logits = type_logits(policy, data, torch.tensor(pref, dtype=torch.float32, device=device),
                                     device)
                refined, obj, info = refine_one(data, device, logits, adj, chains, base, pref,
                                                args.top_m, args.rounds)
                if obj is None:
                    continue
                sel = {t: base[k] for k, t in enumerate(TYPES)}
                cc_sel = chain_counts(A, sel)
                logits_np = {t: logits[t][0].detach().cpu().numpy() for t in TYPES}
                cs_sel = chain_structure(A, sel)
                rows = node_features(emb, logits_np, sel, pref, cc_sel, n, cs_sel)
                for k, (t, idx, feats) in enumerate(rows):
                    keep = refined[k][idx]
                    X_all.append(feats)
                    y_all.append(keep.astype(np.float32))
                stats["records"] += 1
                stats["selected"] += int(sum(r[1].size for r in rows))
                stats["dropped"] += int(sum((r[1].size - refined[k][r[1]].sum()) for k, r in enumerate(rows)))
            print("node-%d file-%d done: records=%d selected=%d dropped=%d"
                  % (size, f, stats["records"], stats["selected"], stats["dropped"]), flush=True)

    X = np.concatenate(X_all, 0)
    y = np.concatenate(y_all, 0)
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, mu=mu, sd=sd)
    print("saved %s  X=%s  keep_rate=%.4f" % (args.out, X.shape, float(y.mean())), flush=True)


if __name__ == "__main__":
    main()
