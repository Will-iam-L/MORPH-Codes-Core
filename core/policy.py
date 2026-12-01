"""Preference-conditioned graph policy used by MORPH.

The online planner is a heterogeneous graph encoder followed by a *serialized*
decoder: ``see`` and ``attack`` nodes are sampled in parallel, ``command`` nodes
are sampled afterwards with a feasibility mask, and ``target`` nodes are always
selected.  A hypernetwork turns the preference vector ``pref`` (M objectives,
``sum(pref) == 1``) into per-node-type scoring parameters, so one model covers
the whole preference simplex.

``encoder_type`` selects the message-passing backbone used in the encoder study:
``hgt`` (HGTConv, the default MORPH design), ``relational`` (one GAT per edge
type) and ``shared`` (a single GAT shared by all relations, i.e. the
relational-encoder ablation).

A critic is registered only when ``use_critic=True``; it regresses the Tchebycheff
cost from pooled node embeddings and the preference vector and is trained with a
separate mean-squared-error objective.

Comments in the copied research code are kept in Chinese where they document
implementation details; the public interfaces are documented in English.
"""
import math

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, HeteroConv, HGTConv, Linear

import problem
from utils import move_to


def sample_data():
    """One generated graph, used only to materialise lazy modules at build time."""
    return problem.create_dataset(nums=2)[0]


def mask_see_attack(data, n_see, n_attack):
    """see/attack 可选掩码（批处理全局索引）：与任一目标相连即可（目标恒全选）。"""
    ts = data.edge_index_dict["target", "to", "see"]
    ta = data.edge_index_dict["target", "to", "attack"]
    see_ok = torch.zeros(n_see, dtype=torch.bool, device=ts.device)
    attack_ok = torch.zeros(n_attack, dtype=torch.bool, device=ta.device)
    see_ok[ts[1]] = True
    attack_ok[ta[1]] = True
    return see_ok, attack_ok


def mask_command_closed(data, sel_see, sel_attack, batched_sizes, batch_size):
    """闭环掩码：command 必须能完成 target->see->command->attack->target。

    与 local 掩码的区别：local 只要求 command 与“某个已选 see”和“某个已选
    attack”相连，两端可以来自不同目标；闭环掩码要求存在同一个目标 t，使得
    已选 see i、已选 attack j 同时满足 t->i、t->j、i->c、j->c。
    """
    t2s = data.edge_index_dict["target", "to", "see"]
    t2a = data.edge_index_dict["target", "to", "attack"]
    sc = data.edge_index_dict["see", "to", "command"]
    ac = data.edge_index_dict["attack", "to", "command"]
    n_t = batched_sizes["target"] // batch_size
    n_s = batched_sizes["see"] // batch_size
    n_c = batched_sizes["command"] // batch_size
    n_a = batched_sizes["attack"] // batch_size
    dev = sc.device
    s2c = {}
    for s, c in zip(sc[0].tolist(), sc[1].tolist()):
        s2c.setdefault(s, []).append(c)
    a2c = {}
    for a, c in zip(ac[0].tolist(), ac[1].tolist()):
        a2c.setdefault(a, []).append(c)
    t2s_l, t2a_l = {}, {}
    for s, d in zip(t2s[0].tolist(), t2s[1].tolist()):
        t2s_l.setdefault(s, []).append(d)
    for s, d in zip(t2a[0].tolist(), t2a[1].tolist()):
        t2a_l.setdefault(s, []).append(d)
    # 转到 CPU numpy：否则逐元素读 GPU 张量会在内层循环里触发 数千次同步
    sel_s = (sel_see.view(batch_size, -1) > 0).cpu().numpy()
    sel_a = (sel_attack.view(batch_size, -1) > 0).cpu().numpy()
    ok = torch.zeros(batch_size * n_c, dtype=torch.bool, device=dev)
    for b in range(batch_size):
        closed = torch.zeros(n_c, dtype=torch.bool, device=dev)
        for t in range(n_t):
            g = b * n_t + t
            cs = set()
            for i in t2s_l.get(g, ()):
                if sel_s[b, i - b * n_s]:
                    cs.update(s2c.get(i, ()))
            if not cs:
                continue
            ca = set()
            for j in t2a_l.get(g, ()):
                if sel_a[b, j - b * n_a]:
                    ca.update(a2c.get(j, ()))
            inter = cs & ca
            if inter:
                # s2c/a2c 存的是批内全局 command 索引，需换成批内局部索引
                idx = torch.as_tensor([c - b * n_c for c in sorted(inter)],
                                      dtype=torch.long, device=dev)
                closed[idx] = True
        ok[b * n_c:(b + 1) * n_c] = closed
    return ok

def mask_command(data, sel_see, sel_attack, batched_sizes, batch_size):
    """command 可选掩码：与已选 see 和已选 attack 均相连（批内按全局偏移索引计算）。

    batched_sizes 为批处理后的总节点数（B*n），内部换算局部规模再计算偏移。
    """
    sc = data.edge_index_dict["see", "to", "command"]
    ac = data.edge_index_dict["attack", "to", "command"]
    n_see = batched_sizes["see"] // batch_size
    n_cmd = batched_sizes["command"] // batch_size
    n_attack = batched_sizes["attack"] // batch_size
    dev = sc.device
    ok = torch.zeros(batch_size * n_cmd, dtype=torch.bool, device=dev)
    sel_see_b = sel_see.view(batch_size, -1)
    sel_attack_b = sel_attack.view(batch_size, -1)
    for b in range(batch_size):
        reach_s = torch.zeros(n_cmd, dtype=torch.bool, device=dev)
        reach_a = torch.zeros(n_cmd, dtype=torch.bool, device=dev)
        for i in torch.nonzero(sel_see_b[b] > 0).flatten().tolist():
            reach_s[sc[1][sc[0] == b * n_see + i] - b * n_cmd] = True
        for i in torch.nonzero(sel_attack_b[b] > 0).flatten().tolist():
            reach_a[ac[1][ac[0] == b * n_attack + i] - b * n_cmd] = True
        ok[b * n_cmd:(b + 1) * n_cmd] = reach_s & reach_a
    return ok


def _chain_adjacency(data):
    """单图闭环关系表：target→see→command→attack→target。"""
    def pairs(a, b):
        return data[(a, "to", b)].edge_index.cpu().numpy()

    see_of_target, cmd_of_see, att_of_cmd, target_of_att = {}, {}, {}, {}
    ts, sc, ca, at = (pairs("target", "see"), pairs("see", "command"),
                      pairs("command", "attack"), pairs("attack", "target"))
    for t, s in zip(ts[0], ts[1]):
        see_of_target.setdefault(int(t), []).append(int(s))
    for s, c in zip(sc[0], sc[1]):
        cmd_of_see.setdefault(int(s), []).append(int(c))
    for c, a in zip(ca[0], ca[1]):
        att_of_cmd.setdefault(int(c), []).append(int(a))
    for a, t in zip(at[0], at[1]):
        target_of_att.setdefault(int(a), set()).add(int(t))
    return see_of_target, cmd_of_see, att_of_cmd, target_of_att


def _has_chain(see_sel, cmd_sel, att_sel, adj):
    see_of_target, cmd_of_see, att_of_cmd, target_of_att = adj
    for t, sees in see_of_target.items():
        for s in sees:
            if not see_sel[s]:
                continue
            for c in cmd_of_see.get(s, ()):
                if not cmd_sel[c]:
                    continue
                for a in att_of_cmd.get(c, ()):
                    if att_sel[a] and t in target_of_att.get(a, ()):
                        return True
    return False


def _minimal_chain_additions(see_sel, cmd_sel, att_sel, adj, prob=None):
    """使子图至少含一条闭环所需的最少新增 (see, command, attack)；无解返回 None。"""
    see_of_target, cmd_of_see, att_of_cmd, target_of_att = adj
    best, best_key = None, None
    for t, sees in see_of_target.items():
        for s in sees:
            for c in cmd_of_see.get(s, ()):
                for a in att_of_cmd.get(c, ()):
                    if t not in target_of_att.get(a, ()):
                        continue
                    adds = (0 if see_sel[s] else 1) + (0 if cmd_sel[c] else 1) + \
                           (0 if att_sel[a] else 1)
                    score = 0.0
                    if prob is not None:
                        for key, idx, on in (("see", s, see_sel[s]),
                                             ("command", c, cmd_sel[c]),
                                             ("attack", a, att_sel[a])):
                            if not on:
                                score += float(prob[key][idx])
                    key = (adds, -score, s, c, a)
                    if best_key is None or key < best_key:
                        best_key, best = key, (s, c, a)
    return best


def das_dennis_recursion(ref_dirs, ref_dir, n_partitions, beta, depth):
    if depth == len(ref_dir) - 1:
        ref_dir[depth] = beta / (1.0 * n_partitions)
        ref_dirs.append(ref_dir[None, :])
    else:
        for i in range(beta + 1):
            ref_dir[depth] = 1.0 * i / (1.0 * n_partitions)
            das_dennis_recursion(ref_dirs, np.copy(ref_dir), n_partitions, beta - i, depth + 1)


def das_dennis(n_partitions, n_dim):
    if n_partitions == 0:
        return np.full((1, n_dim), 1 / n_dim)
    ref_dirs = []
    ref_dir = np.full(n_dim, np.nan)
    das_dennis_recursion(ref_dirs, ref_dir, n_partitions, n_partitions, 0)
    return np.concatenate(ref_dirs, axis=0)


def nondominated(points):
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    keep = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        if not keep[i]:
            continue
        dominated = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
        dominated[i] = False
        if np.any(dominated):
            keep[i] = False
    return points[keep]


def hv_from_points(points):
    return float(HV(ref_point=np.ones(3))(nondominated(points)))


def read_objectives(path):
    frame = pd.read_excel(path)
    cols = ["obj1", "obj2", "obj3"]
    if not set(cols).issubset(frame.columns):
        cols = ["obj1_best_list", "obj2_best_list", "obj3_best_list"]
    return frame[cols].dropna().to_numpy(dtype=float)


class MORPHPolicy(nn.Module):
    """共享 GAT 编码器 + 超网络生成打分头的偏好条件化策略。"""

    def __init__(self, num_objs, hidden=64, heads=8, layers=2,
                 encoder_type="shared", mask_mode="local", use_critic=False,
                 conditioning="hyper"):
        super().__init__()
        self.num_objs = num_objs
        self.hidden = hidden
        self.encoder_type = encoder_type
        self.mask_mode = mask_mode
        self.conditioning = conditioning
        if conditioning not in {"hyper", "concat", "shared"}:
            raise ValueError("未知 conditioning: %s" % conditioning)
        # 偏好条件化温度的可测替身：logits * scale（scale<1 更锐利，>1 更探索）。
        # 仅在推理诊断中设置，训练路径保持默认 1.0。
        self.logit_scale = 1.0
        data = sample_data()
        self.node_types = list(data.node_types)  # ['target','see','command','attack']
        self.lin_in = nn.ModuleDict({t: Linear(-1, hidden) for t in self.node_types})
        self.convs = nn.ModuleList()
        for _ in range(layers):
            if encoder_type == "shared":
                gat = GATConv(hidden, hidden // heads, heads=heads)  # 所有边类型共享同一 GAT
                conv = HeteroConv({et: gat for et in data.metadata()[1]}, aggr="sum")
            elif encoder_type == "relational":
                # 每条关系独立的 GATConv（对应 MO-HGR 的 shared 编码器）
                conv = HeteroConv({et: GATConv(hidden, hidden // heads, heads=heads)
                                   for et in data.metadata()[1]}, aggr="sum")
            elif encoder_type == "hgt":
                conv = HGTConv(hidden, hidden, data.metadata(), heads=heads)
            else:
                raise ValueError("未知 encoder_type: %s" % encoder_type)
            self.convs.append(conv)
        self.lin_out = nn.ModuleDict({t: Linear(hidden, hidden) for t in self.node_types})
        # 超网络：pref -> 每类型打分头参数 (weight: hidden*2, bias: 2)
        head_param = hidden * 2 + 2
        self.hyper_fc1 = nn.Linear(num_objs, 256)
        self.hyper_fc2 = nn.Linear(256, 256)
        self.hyper_out = nn.Linear(256, head_param * (1 if conditioning == "shared" else len(self.node_types)))
        if conditioning == "concat":
            self.concat_heads = nn.ModuleDict({t: nn.Linear(hidden + num_objs, 2) for t in self.node_types})
        # 可选 critic：以四类节点的池化嵌入 + 偏好为输入，回归 TCH 代价。
        # 仅当训练时 use_critic=True 才注册，保证无 critic 的 checkpoint 键集不变。
        self.use_critic = bool(use_critic)
        if self.use_critic:
            pooled = hidden * len(self.node_types) + num_objs
            self.value_fc1 = nn.Linear(pooled, 128)
            self.value_fc2 = nn.Linear(128, 1)

    def value(self, emb, sizes, batch_size, pref):
        """池化节点嵌入 + 偏好 -> 状态价值 (B,)。"""
        feats = [emb[t].view(batch_size, sizes[t] // batch_size, self.hidden).mean(1)
                 for t in self.node_types]
        feats.append(pref)
        h = torch.relu(self.value_fc1(torch.cat(feats, -1)))
        return self.value_fc2(h).squeeze(-1)

    def encode(self, x_dict, edge_index_dict):
        x_dict = {t: self.lin_in[t](x).relu() for t, x in x_dict.items()}
        for conv in self.convs:
            out = conv(x_dict, edge_index_dict)
            x_dict = {t: (out[t] if t in out and out[t] is not None else x_dict[t]) + x_dict[t]
                      for t in x_dict}  # 残差
        return {t: self.lin_out[t](x).relu() for t, x in x_dict.items()}

    def head_params(self, pref):
        """pref (B, M) -> {type: (W (B,h,2), b (B,2))}"""
        if self.conditioning == "concat":
            raise RuntimeError("concat uses learned MLP heads rather than generated parameters")
        h = self.hyper_fc1(pref).relu()
        h = self.hyper_fc2(h).relu()
        if self.conditioning == "shared":
            raw = self.hyper_out(h)
            params = {}
            for t in self.node_types:
                params[t] = (raw[:, : self.hidden * 2].view(-1, self.hidden, 2),
                             raw[:, self.hidden * 2:])
            return params
        raw = self.hyper_out(h).view(pref.size(0), len(self.node_types), -1)
        params = {}
        for k, t in enumerate(self.node_types):
            chunk = raw[:, k, :]
            params[t] = (chunk[:, : self.hidden * 2].view(-1, self.hidden, 2),
                         chunk[:, self.hidden * 2:])
        return params

    def forward(self, data, pref, if_test=False, prescribed_action=None,
                return_logits=False, return_value=False, return_result=True):
        """分阶段采样：see/attack 并行采样（带掩码）→ command 采样（带交集掩码）。

        返回 (get_cost 结果元组, 每实例 logp (B,), action 列表)。
        """
        batch_size = 1 if not hasattr(data, "num_graphs") else data.num_graphs
        sizes = {t: data.x_dict[t].size(0) for t in self.node_types}
        emb = self.encode(data.x_dict, data.edge_index_dict)
        logits = {}
        if self.conditioning == "concat":
            for t in self.node_types:
                x = emb[t].view(batch_size, sizes[t] // batch_size, self.hidden)
                pref_nodes = pref.view(batch_size, 1, self.num_objs).expand(batch_size, x.size(1), self.num_objs)
                logits[t] = self.concat_heads[t](torch.cat((x, pref_nodes), dim=-1)).reshape(-1, 2)
        else:
            params = self.head_params(pref)
            for t in self.node_types:
                x = emb[t].view(batch_size, sizes[t] // batch_size, self.hidden)
                w, b = params[t]
                logits[t] = torch.baddbmm(b.unsqueeze(1), x, w).reshape(-1, 2)  # (B*n, 2)
            if self.logit_scale != 1.0:  # 温度缩放（诊断/推理用）
                logits[t] = logits[t] * self.logit_scale
        if not if_test:
            see_ok, attack_ok = mask_see_attack(data, sizes["see"], sizes["attack"])
            logits["see"][~see_ok, 1] = -math.inf
            logits["attack"][~attack_ok, 1] = -math.inf
        lp_see = torch.log_softmax(logits["see"], -1)
        lp_attack = torch.log_softmax(logits["attack"], -1)
        if prescribed_action is None:
            sel_see = torch.bernoulli(lp_see[:, 1].exp().clamp(1e-9, 1 - 1e-9))
            sel_attack = torch.bernoulli(lp_attack[:, 1].exp().clamp(1e-9, 1 - 1e-9))
        else:
            _, sel_see, _, sel_attack = prescribed_action
        if not if_test:
            _mask_fn = (mask_command_closed if self.mask_mode == "closed"
                        else mask_command)
            cmd_ok = _mask_fn(data, sel_see, sel_attack, sizes, batch_size)
            logits["command"][~cmd_ok, 1] = -math.inf
        lp_cmd = torch.log_softmax(logits["command"], -1)
        sel_cmd = (torch.bernoulli(lp_cmd[:, 1].exp().clamp(1e-9, 1 - 1e-9))
                   if prescribed_action is None else prescribed_action[2])
        n_s, n_c, n_a = (sizes[t] // batch_size for t in ("see", "command", "attack"))
        lp_see_sel = lp_see.gather(1, sel_see.long().unsqueeze(1)).squeeze(1)
        lp_attack_sel = lp_attack.gather(1, sel_attack.long().unsqueeze(1)).squeeze(1)
        lp_cmd_sel = lp_cmd.gather(1, sel_cmd.long().unsqueeze(1)).squeeze(1)
        logp = (lp_see_sel.view(batch_size, n_s).sum(-1)
                + lp_attack_sel.view(batch_size, n_a).sum(-1)
                + lp_cmd_sel.view(batch_size, n_c).sum(-1))
        action = [torch.ones(batch_size * (sizes["target"] // batch_size),
                             device=sel_see.device), sel_see, sel_cmd, sel_attack]
        # ``return_result=False`` decodes without scoring, so a caller can rank
        # the decoded plans with an equivalent vectorised evaluator and pay for
        # one canonical evaluation of the selected plan instead of all of them.
        result = problem.get_cost(data, action, pref, "tch") if return_result else None
        value = None
        if return_value:
            value = self.value(emb, sizes, batch_size, pref)
        if return_logits:
            # Keep logits for auxiliary training objectives.  Existing callers
            # retain the original three-value return contract.
            return result, logp, action, logits
        if return_value:
            return result, logp, action, value
        return result, logp, action
