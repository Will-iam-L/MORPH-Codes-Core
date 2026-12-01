"""Vectorised evaluator for closed-loop kill-chain plans (screening for CMD).

Re-implements ``problem.get_cost`` / ``count_max_dist`` for a *single* instance
``data`` and a batch of selection masks, so the thousands of candidate plans
created by chain-minimality refinement are scored with a few tensor contractions
instead of one ``Batch.from_data_list`` + ``to_dense_adj`` per candidate.

Formulas follow ``problem.py`` line by line (three-objective Tchebycheff):

    num_matrix = A_ts @ A_sc @ A_ca @ A_at         (sub-graph of selected nodes)
    quantity   = |X| / N
    validity   = #targets with >= 1 closed chain / n_T
    agility    = (total chain duration / #chains) / max chain duration (all selected)
    redundancy = (mean chains per target) / (mean chains per target, all selected)
    obj1 = ((1-validity) + quantity) / 2
    obj2 = ((1-validity) + agility) / 2
    obj3 = ((1-validity) + (1-redundancy)) / 2
    TCH  = max_m pref_m * obj_m,   and 100 for plans with no closed chain

Everything is accumulated in float64 (the canonical evaluator's dtype for the
chain statistics).  ``refine_chain`` still re-checks the accepted candidate with
``problem.get_cost``, so screening cannot change an accept/reject decision.
"""
import numpy as np
import torch
from torch_geometric.data import Batch

import problem

TYPES = ("target", "see", "command", "attack")


def _dense_adj(data, edge_type, n_src, n_dst, device):
    src, dst = data.edge_index_dict[edge_type].detach().cpu().numpy()
    adj = np.zeros((n_src, n_dst), dtype=np.float64)
    ok = (src < n_src) & (dst < n_dst)
    adj[src[ok], dst[ok]] = 1.0
    return torch.as_tensor(adj, device=device)


class FastEvaluator:
    """Score batches of selection masks for a single instance."""

    def __init__(self, data, device, chunk=64):
        self.data = data
        self.device = device
        self.chunk = chunk
        self.n = {t: int(data[t].num_nodes) for t in TYPES}
        nT, nS, nC, nA = (self.n["target"], self.n["see"], self.n["command"], self.n["attack"])
        self.N = nT + nS + nC + nA

        self.A1 = _dense_adj(data, ("target", "to", "see"), nT, nS, device)
        self.A2 = _dense_adj(data, ("see", "to", "command"), nS, nC, device)
        self.A3 = _dense_adj(data, ("command", "to", "attack"), nC, nA, device)
        self.A4 = _dense_adj(data, ("attack", "to", "target"), nA, nT, device)

        sees = data["see"].x.detach().to(device).double()
        commands = data["command"].x.detach().to(device).double()
        attacks = data["attack"].x.detach().to(device).double()
        targets = data["target"].x.detach().to(device).double()

        self.x_ts = ((sees[:, 1] * 10.0).unsqueeze(0).expand(nT, nS)).contiguous()
        self.z_ca = ((commands[:, 1] * 10.0).unsqueeze(1).expand(nC, nA)).contiguous()
        distance = torch.cdist(attacks[:, :2], targets[:, :2])
        self.k_at = distance / (attacks[:, 3].unsqueeze(1) * 100.0) * 60.0 + attacks[:, 2].unsqueeze(1) * 10.0

        # constants of the canonical evaluator: all-selected max duration and mean chain count
        full_chains = torch.diag(self.A1 @ self.A2 @ self.A3 @ self.A4)
        self.avg_chains_all = max(float(full_chains.mean()), 1e-9)
        self.max_ssl_dist = max(self._canonical_all_selected_max_dist(), 1e-9)

    def _canonical_all_selected_max_dist(self):
        # ``count_max_dist`` walks the edge indices through numpy, so run this one-off
        # call on a CPU copy of the instance.
        batch = Batch.from_data_list([self.data]).to("cpu")
        pi = [torch.ones(self.n[t], dtype=torch.float32, device="cpu") for t in TYPES]
        _, max_dist = problem.count_max_dist(batch, pi, 1)
        return float(max_dist[0] if torch.is_tensor(max_dist) else max_dist)

    def _masks(self, selections):
        out = []
        for i, t in enumerate(TYPES):
            block = torch.as_tensor(np.asarray(selections[i], dtype=np.float64), device=self.device)
            if block.ndim == 1:
                block = block.reshape(1, -1)
            out.append(block)
        return out

    def score(self, selections, pref):
        """selections: list of four [B, n_type] 0/1 arrays. Returns (tch, objs, chains)."""
        sel_t, sel_s, sel_c, sel_a = self._masks(selections)
        B = sel_t.shape[0]
        w = torch.as_tensor(pref, dtype=torch.float64, device=self.device).reshape(-1)

        tch = torch.empty(B, dtype=torch.float64, device=self.device)
        objs = torch.empty(B, 3, dtype=torch.float64, device=self.device)
        chains_out = torch.empty(B, dtype=torch.float64, device=self.device)

        for start in range(0, B, self.chunk):
            stop = min(start + self.chunk, B)
            st, ss, sc, sa = sel_t[start:stop], sel_s[start:stop], sel_c[start:stop], sel_a[start:stop]
            E1 = self.A1.unsqueeze(0) * st.unsqueeze(2) * ss.unsqueeze(1)
            E2 = self.A2.unsqueeze(0) * ss.unsqueeze(2) * sc.unsqueeze(1)
            E3 = self.A3.unsqueeze(0) * sc.unsqueeze(2) * sa.unsqueeze(1)
            E4 = self.A4.unsqueeze(0) * sa.unsqueeze(2) * st.unsqueeze(1)

            num_matrix = E1 @ E2 @ E3 @ E4
            chains = torch.diagonal(num_matrix, dim1=1, dim2=2)          # [b, T]
            n_chain = chains.sum(dim=1).clamp(min=1.0)

            n_x = torch.einsum("bsc,bca,bat->bts", E2, E3, E4)
            n_z = torch.einsum("bts,bsc,bat->bca", E1, E2, E4)
            n_k = torch.einsum("bts,bsc,bca->bat", E1, E2, E3)
            # ``count_max_dist`` zeroes the duration of every edge that is absent or
            # unselected, so the duration tensor must be masked by its own edge mask.
            x_masked = self.x_ts.unsqueeze(0) * E1
            z_masked = self.z_ca.unsqueeze(0) * E3
            k_masked = self.k_at.unsqueeze(0) * E4
            dist_sum = (x_masked * n_x).sum(dim=(1, 2)) \
                + (z_masked * n_z).sum(dim=(1, 2)) \
                + (k_masked * n_k).sum(dim=(1, 2))

            n_nodes = st.sum(1) + ss.sum(1) + sc.sum(1) + sa.sum(1)
            quantity = n_nodes / self.N
            validity = (chains > 0).sum(dim=1).double() / self.n["target"]
            agility = (dist_sum / n_chain) / self.max_ssl_dist
            redundancy = chains.mean(dim=1) / self.avg_chains_all

            obj1 = ((1.0 - validity) + quantity) / 2.0
            obj2 = ((1.0 - validity) + agility) / 2.0
            obj3 = ((1.0 - validity) + (1.0 - redundancy)) / 2.0
            block_tch = torch.max(torch.stack([w[0] * obj1, w[1] * obj2, w[2] * obj3]), dim=0).values
            invalid = validity == 0.0
            block_tch = torch.where(invalid, torch.full_like(block_tch, 100.0), block_tch)

            tch[start:stop] = block_tch
            objs[start:stop, 0] = obj1
            objs[start:stop, 1] = obj2
            objs[start:stop, 2] = obj3
            chains_out[start:stop] = chains.sum(dim=1)

        return tch.cpu().numpy(), objs.cpu().numpy(), chains_out.cpu().numpy()


def canonical_cost(data, action, pref, device="cpu"):
    """Reference value from ``problem.get_cost`` for a single plan (runs on CPU)."""
    batch = Batch.from_data_list([data]).to("cpu")
    flat = [torch.as_tensor(np.asarray(action[i], dtype=np.float32).reshape(-1), device="cpu")
            for i in range(4)]
    pref_b = torch.as_tensor(np.asarray(pref, dtype=np.float32).reshape(1, -1), device="cpu")
    out = problem.get_cost(batch, flat, pref_b, "tch")
    return float(np.asarray(out[0]).reshape(-1)[0])


def verify(data, device, pref, selections, tol=1e-6):
    """Compare vectorised scores with the canonical evaluator."""
    fe = FastEvaluator(data, device)
    tch, objs, _ = fe.score(selections, pref)
    worst = 0.0
    for i in range(len(tch)):
        ref = canonical_cost(data, [np.asarray(s)[i] for s in selections], pref, device)
        worst = max(worst, abs(float(tch[i]) - ref))
    return worst
