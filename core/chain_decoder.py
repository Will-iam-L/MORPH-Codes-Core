"""链级解码：以闭环链为动作单位。

一条链 = target -> see -> command -> attack -> target（首末同目标）。
对每个 target 采样 q 条链：先按打分在邻接集合里抽 see，再抽 command，再抽
attack（要求 attack 回到同一 target），最后取并集得到节点选择。

- 可行性按构造成立（每一步都从邻接表取），不需要掩码、重采样或补全；
- 链数 q 是显式预算，直接对应"冗余"这一维度；
- log_prob 为各步对数概率之和，可直接接回现有 REINFORCE/POMO 训练管线。

本模块只提供解码，不含训练。
"""

import math

import numpy as np
import torch


def type_logits(policy, data, pref, device):
    """返回 {type: (1, n, 2)} 的偏好条件化打分（未加掩码，与 psl_v3 一致）。"""
    sizes = {t: data.x_dict[t].size(0) for t in ("target", "see", "command", "attack")}
    if pref.dim() == 1:
        pref = pref.view(1, -1)
    with torch.no_grad():
        emb = policy.encode(data.x_dict, data.edge_index_dict)
        params = policy.head_params(pref)
        logits = {}
        for t in ("target", "see", "command", "attack"):
            x = emb[t].view(1, sizes[t], policy.hidden)
            w, b = params[t]
            logits[t] = torch.baddbmm(b.unsqueeze(1), x, w).reshape(1, sizes[t], 2)
    return logits


def _cat_probs(logits_row, idx, device):
    """在候选下标 idx 上做 softmax（使用类别 1 的打分），返回概率张量。"""
    idx_t = torch.tensor(idx, dtype=torch.long, device=device)
    scores = logits_row[idx_t, 1]
    return torch.softmax(scores, dim=-1), idx_t


def chain_decode(policy, data, pref, adj, q=2, device=None, stochastic=True,
                 generator=None, logits=None):
    """采样 q 条链/target，返回 actions 与 log_prob。

    logits 可传入预先算好的 {type: (1, n, 2)} 以避免每步重复编码。
    """
    device = device or next(policy.parameters()).device
    sizes = {t: data.x_dict[t].size(0) for t in ("target", "see", "command", "attack")}
    if logits is None:
        logits = type_logits(policy, data, pref.view(1, -1) if pref.dim() == 1 else pref, device)
    see_of_target, cmd_of_see, att_of_cmd, target_of_att = adj
    see_sel = np.zeros(sizes["see"], bool)
    cmd_sel = np.zeros(sizes["command"], bool)
    att_sel = np.zeros(sizes["attack"], bool)
    log_prob = torch.zeros((), device=device)
    n_chains, dead = 0, 0
    for t in range(sizes["target"]):
        cand_s = [s for s in see_of_target.get(t, [])]
        if not cand_s:
            continue
        for _ in range(q):
            ps, idx_s = _cat_probs(logits["see"][0], cand_s, device)
            if stochastic:
                si = int(torch.multinomial(ps, 1, generator=generator))
            else:
                si = int(torch.argmax(ps))
            s = int(idx_s[si])
            log_prob = log_prob + torch.log(ps[si].clamp_min(1e-12))
            cand_c = [c for c in cmd_of_see.get(s, [])]
            if not cand_c:
                dead += 1
                continue
            pc, idx_c = _cat_probs(logits["command"][0], cand_c, device)
            ci = int(torch.multinomial(pc, 1, generator=generator)) if stochastic else int(torch.argmax(pc))
            c = int(idx_c[ci])
            log_prob = log_prob + torch.log(pc[ci].clamp_min(1e-12))
            cand_a = [a for a in att_of_cmd.get(c, []) if t in target_of_att.get(a, ())]
            if not cand_a:
                dead += 1
                continue
            pa, idx_a = _cat_probs(logits["attack"][0], cand_a, device)
            ai = int(torch.multinomial(pa, 1, generator=generator)) if stochastic else int(torch.argmax(pa))
            a = int(idx_a[ai])
            log_prob = log_prob + torch.log(pa[ai].clamp_min(1e-12))
            see_sel[s] = True
            cmd_sel[c] = True
            att_sel[a] = True
            n_chains += 1
    actions = [
        torch.ones(1, sizes["target"], dtype=torch.float32, device=device),
        torch.tensor(see_sel, dtype=torch.float32, device=device).view(1, -1),
        torch.tensor(cmd_sel, dtype=torch.float32, device=device).view(1, -1),
        torch.tensor(att_sel, dtype=torch.float32, device=device).view(1, -1),
    ]
    stats = {"chains": n_chains, "dead_ends": dead,
             "n_see": int(see_sel.sum()), "n_command": int(cmd_sel.sum()),
             "n_attack": int(att_sel.sum())}
    return actions, log_prob, stats
