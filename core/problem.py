from torch_geometric.data import HeteroData
import torch
import math
from utils import move_to
import numpy as np
from torch_geometric.utils import to_dense_adj

'''
生成ssw异质图，特征都是2维（位置坐标）
四类节点（node_type）：target目标，see侦查，command指挥，attack打击
按顺序相连，打击与目标节点连接
'''


# 注意：pi[0]是目标节点，pi[1]侦察see节点，pi[2]是指挥command节点, pi[3]是打击attack节点

def create_data(num_target=10, num_attack=40, num_command=20, num_see=30):

    data = HeteroData()
    # 目标节点
    data['target'].x = torch.rand(num_target, 2)*0.5+0.5  # 在[0.5,1)之间
    # 打击节点坐标，打击准备时间，打击速度
    attack_time = torch.randint(1, 10, (num_attack, 1)) / 10
    attack_x = torch.rand(num_attack, 2)*0.5  # 在[0,0.5]之间
    attack_speed = torch.rand(num_attack, 1) * 0.4 + 0.1  # 在[0.1,0.5)之间
    data['attack'].x = torch.cat((attack_x, attack_time, attack_speed), dim=1)
    # 侦察节点
    see_time = torch.randint(1, 10, (num_see, 1)) / 10
    see_extra = torch.zeros(num_see, 1)
    data['see'].x = torch.cat((see_extra, see_time), dim=1)
    # 决策节点
    command_time = torch.randint(1, 10, (num_command, 1)) / 10
    command_extra = torch.zeros(num_command, 1)
    data['command'].x = torch.cat((command_extra, command_time), dim=1)

    e_target_see, e_target_attack, e_command_see, e_command_attack = [], [], [], []
    for i in range(num_target):
        for j in range(num_see):
            # 以0.5的概率连接
            if np.random.rand() < 0.5:
                e_target_see.append([i, j])
    def _edge_tensor(edges):
        # Keep empty edge stores two-dimensional so PyG accepts sparse/degenerate graphs.
        return torch.tensor(edges, dtype=torch.long).reshape(-1, 2)

    e_target_see = _edge_tensor(e_target_see)
    for i in range(num_target):
        for j in range(num_attack):
            if np.random.rand() < 0.5:
                e_target_attack.append([i, j])
    e_target_attack = _edge_tensor(e_target_attack)
    for i in range(num_command):
        for j in range(num_see):
            if np.random.rand() < 0.5:
                e_command_see.append([i, j])
    e_command_see = _edge_tensor(e_command_see)
    for i in range(num_command):
        for j in range(num_attack):
            if np.random.rand() < 0.5:
                e_command_attack.append([i, j])
    e_command_attack = _edge_tensor(e_command_attack)

    data['target', 'see'].edge_index = e_target_see.t()
    data['target', 'attack'].edge_index = e_target_attack.t()
    data['command', 'see'].edge_index = e_command_see.t()
    data['command', 'attack'].edge_index = e_command_attack.t()
    # 无向图
    data['see', 'target'].edge_index = e_target_see[:, [1, 0]].t()
    data['attack', 'target'].edge_index = e_target_attack[:, [1, 0]].t()
    data['see', 'command'].edge_index = e_command_see[:, [1, 0]].t()
    data['attack', 'command'].edge_index = e_command_attack[:, [1, 0]].t()

    return data


def create_dataset(nums=10000, num_target=10, num_attack=40, num_command=20, num_see=30, use_cuda=False):

    dataset = []
    for i in range(nums):
        dataset.append(
            create_data(num_target, num_attack, num_command, num_see).to(torch.device("cuda:0" if use_cuda else "cpu")))
    return dataset



def count_max_dist(data, pi, batch_size=1):
    """Return total and maximum closed-chain duration without a 5-D path tensor.

    Missing edges and unselected nodes retain the historical zero-contribution
    convention. The total is computed by factorization; the maximum uses
    max-plus dynamic programming over the four graph layers.
    """
    num_target = int(len(pi[0]) / batch_size)
    num_see = int(len(pi[1]) / batch_size)
    num_command = int(len(pi[2]) / batch_size)
    num_attack = int(len(pi[3]) / batch_size)
    device = data['target'].x.device
    targets = data['target'].x.reshape(batch_size, num_target, 2)
    sees = data['see'].x.reshape(batch_size, num_see, 2)
    commands = data['command'].x.reshape(batch_size, num_command, 2)
    attacks = data['attack'].x.reshape(batch_size, num_attack, 4)

    selected = [torch.as_tensor(p, device=device).reshape(batch_size, -1) > 0 for p in pi]

    def layer_edges(edge_type, n_src, n_dst):
        edge_index = data.edge_index_dict[edge_type].detach().cpu().numpy()
        src, dst = edge_index
        batch_ids = src // n_src
        adj = np.zeros((batch_size, n_src, n_dst), dtype=np.bool_)
        valid = (batch_ids < batch_size) & (dst // n_dst == batch_ids)
        adj[batch_ids[valid], src[valid] % n_src, dst[valid] % n_dst] = True
        return torch.as_tensor(adj, device=device)

    adj_ts = layer_edges(('target', 'to', 'see'), num_target, num_see)
    adj_sc = layer_edges(('see', 'to', 'command'), num_see, num_command)
    adj_ca = layer_edges(('command', 'to', 'attack'), num_command, num_attack)
    adj_at = layer_edges(('attack', 'to', 'target'), num_attack, num_target)

    x = (sees[:, None, :, 1] * 10).expand(-1, num_target, -1)
    y = torch.zeros((batch_size, num_see, num_command), device=device)
    z = (commands[:, :, None, 1] * 10).expand(-1, -1, num_attack)
    distance = torch.cdist(attacks[:, :, :2], targets)
    k = distance / (attacks[:, :, None, -1] * 100) * 60 + attacks[:, :, None, 2] * 10

    masks = [selected[0][:, :, None] & selected[1][:, None, :],
             selected[1][:, :, None] & selected[2][:, None, :],
             selected[2][:, :, None] & selected[3][:, None, :],
             selected[3][:, :, None] & selected[0][:, None, :]]
    edge_masks = [adj_ts & masks[0], adj_sc & masks[1], adj_ca & masks[2], adj_at & masks[3]]
    x = torch.where(edge_masks[0], x, torch.zeros_like(x)).cpu().numpy()
    y = torch.where(edge_masks[1], y, torch.zeros_like(y)).cpu().numpy()
    z = torch.where(edge_masks[2], z, torch.zeros_like(z)).cpu().numpy()
    k = torch.where(edge_masks[3], k, torch.zeros_like(k)).cpu().numpy()

    # Factorized sum over all closed paths, weighted by the number of
    # compatible edges in the other three layers.
    dist_sum = np.zeros(batch_size, dtype=np.float64)
    for b in range(batch_size):
        ats, asc, aca, aat = [m[b].cpu().numpy().astype(float) for m in edge_masks]
        n_x = np.einsum('sc,ca,at->ts', asc, aca, aat)
        n_y = np.einsum('ts,ca,at->sc', ats, aca, aat)
        n_z = np.einsum('ts,sc,at->ca', ats, asc, aat)
        n_k = np.einsum('ts,sc,ca->at', ats, asc, aca)
        dist_sum[b] = np.sum(x[b] * n_x) + np.sum(y[b] * n_y) + np.sum(z[b] * n_z) + np.sum(k[b] * n_k)

    # Max-plus DP: target -> see -> command -> attack -> same target.
    max_dist = np.zeros(batch_size, dtype=np.float64)
    for b in range(batch_size):
        ats, asc, aca, aat = [m[b].cpu().numpy().astype(bool) for m in edge_masks]
        neg_inf = -np.inf
        tx = np.where(ats, x[b], neg_inf)
        sy = np.where(asc, y[b], neg_inf)
        za = np.where(aca, z[b], neg_inf)
        at = np.where(aat, k[b], neg_inf)
        target_to_command = np.max(tx[:, :, None] + sy[None, :, :], axis=1)
        target_to_attack = np.max(target_to_command[:, :, None] + za[None, :, :], axis=1)
        closed_paths = target_to_attack + at.T
        finite = np.isfinite(closed_paths)
        max_dist[b] = float(np.max(closed_paths[finite])) if np.any(finite) else 0.0

    if batch_size == 1:
        return float(dist_sum[0]), float(max_dist[0])
    return dist_sum, max_dist



def get_cost(data, pi, pref, aggregation):
    batch_size = data.num_graphs
    # 转换成邻接矩阵
    adj_target_see = to_dense_adj(data.edge_index_dict['target', 'to', 'see'],
                                  max_num_nodes=max(len(pi[0]), len(pi[1]))).squeeze(0)
    adj_see_command = to_dense_adj(data.edge_index_dict['see', 'to', 'command'],
                                   max_num_nodes=max(len(pi[1]), len(pi[2]))).squeeze(0)
    adj_command_attack = to_dense_adj(data.edge_index_dict['command', 'to', 'attack'],
                                      max_num_nodes=max(len(pi[2]), len(pi[3]))).squeeze(0)
    adj_attack_target = to_dense_adj(data.edge_index_dict['attack', 'to', 'target'],
                                     max_num_nodes=max(len(pi[3]), len(pi[0]))).squeeze(0)
    idx_target, idx_see, idx_command, idx_attack = torch.nonzero(pi[0]).squeeze(-1), torch.nonzero(pi[1]).squeeze(-1), \
        torch.nonzero(pi[2]).squeeze(-1), torch.nonzero(pi[3]).squeeze(-1)
    adj_target_see_ = adj_target_see[idx_target.tolist(), :][:, idx_see.tolist()]
    adj_see_command_ = adj_see_command[idx_see.tolist(), :][:, idx_command.tolist()]
    adj_command_attack_ = adj_command_attack[idx_command.tolist(), :][:, idx_attack.tolist()]
    adj_attack_target_ = adj_attack_target[idx_attack.tolist(), :][:, idx_target.tolist()]
    num_matrix = adj_target_see_.matmul(adj_see_command_).matmul(adj_command_attack_).matmul(adj_attack_target_)
    # 选择的节点数量
    num_nodes = (torch.reshape(pi[0], [batch_size, int(len(pi[0]) / batch_size)]) > 0).sum(-1) + \
                (torch.reshape(pi[1], [batch_size, int(len(pi[1]) / batch_size)]) > 0).sum(-1) + \
                (torch.reshape(pi[2], [batch_size, int(len(pi[2]) / batch_size)]) > 0).sum(-1) + \
                (torch.reshape(pi[3], [batch_size, int(len(pi[3]) / batch_size)]) > 0).sum(-1)

    # ssl的数量
    num_ssl = torch.diag(num_matrix)
    num_ssl_all = move_to(torch.zeros(len(pi[0]), ), num_ssl.device).index_copy_(0, idx_target, num_ssl)
    num_ssl_all_batch = torch.reshape(num_ssl_all.clone().detach(), [batch_size, int(len(num_ssl_all) / batch_size)])
    avg_num_ssl_batch = num_ssl_all_batch.clone().detach().mean(-1).unsqueeze(-1)

    # 任务完成度
    completeness = (num_ssl_all_batch.clone().detach() > 0).sum(-1) / (len(pi[0]) / batch_size)

    # 最大距离
    dist_sum_list, _ = count_max_dist(data, pi, batch_size)
    # 数值防护：零链解的分母 clamp 到 1，避免 0/0 产生 NaN（无效解随后统一标记）
    num_ssl_sum = num_ssl.reshape(batch_size, int(len(pi[0]) / batch_size)).sum(-1)
    avg_ssl_time = torch.tensor(dist_sum_list).to(num_ssl.device) / num_ssl_sum.clamp(min=1.0)


    # 将pi改成元素全为1
    pi_all_1 = [torch.ones_like(pi[i].clone().detach()) for i in range(4)]
    idx_target_1, idx_see_1, idx_command_1, idx_attack_1 = torch.nonzero(pi_all_1[0]).squeeze(-1), \
        torch.nonzero(pi_all_1[1]).squeeze(-1), torch.nonzero(pi_all_1[2]).squeeze(-1), \
        torch.nonzero(pi_all_1[3]).squeeze(-1)
    adj_target_see_1 = adj_target_see[idx_target_1.tolist(), :][:, idx_see_1.tolist()]
    adj_see_command_1 = adj_see_command[idx_see_1.tolist(), :][:, idx_command_1.tolist()]
    adj_command_attack_1 = adj_command_attack[idx_command_1.tolist(), :][:, idx_attack_1.tolist()]
    adj_attack_target_1 = adj_attack_target[idx_attack_1.tolist(), :][:, idx_target_1.tolist()]
    num_matrix_1 = adj_target_see_1.matmul(adj_see_command_1).matmul(adj_command_attack_1).matmul(adj_attack_target_1)
    num_ssl_1 = torch.diag(num_matrix_1)
    num_ssl_all_1 = move_to(torch.zeros(len(pi[0]), ), num_ssl.device)
    num_ssl_all_1 = num_ssl_all_1.index_copy_(0, idx_target_1, num_ssl_1)
    num_ssl_all_batch_1 = torch.reshape(num_ssl_all_1.clone().detach(), [batch_size, int(len(num_ssl_all_1) / batch_size)])
    avg_num_ssl_batch_1 = num_ssl_all_batch_1.mean(-1).unsqueeze(-1)

    # 为了归一化avg_ssl_time, 需要知道全选节点时的最长SSL时间是多少
    _, max_dist_list_1 = count_max_dist(data, pi_all_1, batch_size)
    # 数值防护：极端小图全选也可能零链（max_ssl_dist=0），clamp 防除零
    max_ssl_dist = torch.tensor(max_dist_list_1).to(num_ssl.device).clamp(min=1e-9)


    # 计算网络中各个所选节点的度（只管我方装备，不管target）
    see_degree = torch.count_nonzero(adj_see_command_, dim=1) + torch.count_nonzero(adj_target_see_, dim=0)
    command_degree = torch.count_nonzero(adj_command_attack_, dim=1) + torch.count_nonzero(adj_see_command_, dim=0)
    attack_degree = torch.count_nonzero(adj_attack_target_, dim=1) + torch.count_nonzero(adj_command_attack_, dim=0)
    # 再将这三个度回归到原始长度，空缺的为0
    see_degree = move_to(torch.zeros(len(pi[1]), ), see_degree.device).to(torch.int64).index_copy_(0, idx_see,
                                                                                                   see_degree).reshape(
        batch_size, int(len(pi[1]) / batch_size))
    command_degree = move_to(torch.zeros(len(pi[2]), ), command_degree.device).to(torch.int64).index_copy_(0,
                                                                                                           idx_command,
                                                                                                           command_degree).reshape(
        batch_size, int(len(pi[2]) / batch_size))
    attack_degree = move_to(torch.zeros(len(pi[3]), ), attack_degree.device).to(torch.int64).index_copy_(0, idx_attack,
                                                                                                         attack_degree).reshape(
        batch_size, int(len(pi[3]) / batch_size))
    # 取每行的最大值
    see_degree_max, _ = torch.max(see_degree, dim=1)
    command_degree_max, _ = torch.max(command_degree, dim=1)
    attack_degree_max, _ = torch.max(attack_degree, dim=1)

    max_degree = torch.cat(
        (see_degree_max.unsqueeze(-1), command_degree_max.unsqueeze(-1), attack_degree_max.unsqueeze(-1)), dim=-1)
    max_degree, _ = torch.max(max_degree.clone().detach(), dim=1)

    # 1. 敏捷性agility：平均ssl长度
    agility = (avg_ssl_time.clone().detach() / max_ssl_dist.clone().detach() )  # 归一化计算全选点时的最长SSL长度
    # 2. 数量quantity：节点数量占比
    quantity = (num_nodes.clone().detach() / (data.num_nodes / batch_size))
    # 3. 有效性validity：任务完成度
    validity = completeness.clone().detach()
    # 4. 冗余性redundancy：每个敌方目标的ss链数量的均值
    redundancy = (avg_num_ssl_batch.clone().detach() / avg_num_ssl_batch_1.clone().detach().clamp(min=1e-9)).squeeze(-1)   # 归一化通过计算出全选点时的SSL数量
    # 5. 风险性risk：min max {SSW中各个节点的度}
    risk = (max_degree.clone().detach()  / (data.num_nodes / batch_size))

    # 最小化cost： 最大化任务完成度，最小化节点数量，最小化最长SSL长度，最大化冗余性，最小化风险性
    result = 0.2 * (1 - validity.clone().detach()) + 0.2 * quantity.clone().detach()  + 0.2 * agility.clone().detach()  + 0.2 * (1 - redundancy.clone().detach() ) + 0.2 * risk.clone().detach()
    result = result.clone().detach() * 10

    # 下面针对多目标情况下的cost计算
    if pref.shape[-1] == 3:
        obj1 = ((1 - validity) + quantity)/2
        obj2 = ((1 - validity) + agility)/2
        obj3 = ((1 - validity) + (1 - redundancy))/2
        obj4 = None
        obj5 = None
    elif pref.shape[-1] == 5:
        obj1 = quantity
        obj2 = agility
        obj3 = 1-redundancy
        obj4 = 1-validity
        obj5 = risk


    result[completeness == 0] = 100.0
    # 如果completeness有0元素，打印出来
    if (completeness == 0).sum() > 0:
        print('存在completeness为0的元素，result被设置为100.0，数量为：', (completeness == 0).sum().item())



    if pref is None:  # 单目标情况
        return result, None, None, None, None, None
    else:

        if pref.shape[-1] == 3:
            if aggregation=='tch':
                # result_MO = pref[0] * obj1 + pref[1] * obj2 + pref[2] * obj3
                temp = torch.cat(((pref[:, 0]*obj1).unsqueeze(-1), (pref[:, 1]*obj2).unsqueeze(-1), (pref[:, 2]*obj3).unsqueeze(-1)), dim=-1)
                result_MO, _ = torch.max(temp, dim=-1)
            elif aggregation=='ws':
                result_MO = pref[:, 0] * obj1 + pref[:, 1] * obj2 + pref[:, 2] * obj3

        elif pref.shape[-1] == 5:
            if aggregation == 'tch':
                temp = torch.cat(((pref[:, 0] * obj1).unsqueeze(-1), (pref[:, 1] * obj2).unsqueeze(-1),
                                  (pref[:, 2] * obj3).unsqueeze(-1), (pref[:, 3] * obj4).unsqueeze(-1),
                                    (pref[:, 4] * obj5).unsqueeze(-1)), dim=-1)
                result_MO, _ = torch.max(temp, dim=-1)
            elif aggregation == 'ws':
                result_MO = pref[:, 0] * obj1 + pref[:, 1] * obj2 + pref[:, 2] * obj3 + pref[:, 3] * obj4 + pref[:, 4] * obj5

        result_MO[completeness == 0] = 100.0

        # 无效解（零杀伤链）统一标记：所有目标值置 NaN，供测试流程过滤，不参与 ND 排序与 HV
        invalid_mask = completeness == 0
        if invalid_mask.any():
            obj1 = obj1.masked_fill(invalid_mask, float("nan"))
            obj2 = obj2.masked_fill(invalid_mask, float("nan"))
            obj3 = obj3.masked_fill(invalid_mask, float("nan"))
            if pref.shape[-1] == 5:
                obj4 = obj4.masked_fill(invalid_mask, float("nan"))
                obj5 = obj5.masked_fill(invalid_mask, float("nan"))

        return result_MO, obj1, obj2, obj3, obj4, obj5



def get_cost_nobatch(data, pi, pref, aggregation='tch'):
    # 简化图，形成最终的杀伤网
    # 转换成邻接矩阵
    adj_target_see = to_dense_adj(data.edge_index_dict['target', 'to', 'see'],
                                  max_num_nodes=max(len(pi[0]), len(pi[1]))).squeeze(0)
    adj_see_command = to_dense_adj(data.edge_index_dict['see', 'to', 'command'],
                                   max_num_nodes=max(len(pi[1]), len(pi[2]))).squeeze(0)
    adj_command_attack = to_dense_adj(data.edge_index_dict['command', 'to', 'attack'],
                                      max_num_nodes=max(len(pi[2]), len(pi[3]))).squeeze(0)
    adj_attack_target = to_dense_adj(data.edge_index_dict['attack', 'to', 'target'],
                                     max_num_nodes=max(len(pi[3]), len(pi[0]))).squeeze(0)
    idx_target, idx_see, idx_command, idx_attack = torch.nonzero(pi[0]).squeeze(-1), torch.nonzero(pi[1]).squeeze(-1), \
        torch.nonzero(pi[2]).squeeze(-1), torch.nonzero(pi[3]).squeeze(-1)
    adj_target_see_ = adj_target_see[idx_target.tolist(), :][:, idx_see.tolist()]
    adj_see_command_ = adj_see_command[idx_see.tolist(), :][:, idx_command.tolist()]
    adj_command_attack_ = adj_command_attack[idx_command.tolist(), :][:, idx_attack.tolist()]
    adj_attack_target_ = adj_attack_target[idx_attack.tolist(), :][:, idx_target.tolist()]
    num_matrix = adj_target_see_.matmul(adj_see_command_).matmul(adj_command_attack_).matmul(adj_attack_target_)
    # 选择的节点数量
    num_nodes = len(idx_see) + len(idx_attack) + len(idx_target) + len(idx_command)

    # ssl的数量
    num_ssl = torch.diag(num_matrix)
    # num_ssl的均值
    avg_num_ssl = num_ssl.mean()  # torch类型

    # 任务完成度
    completeness = len(num_ssl[num_ssl > 0]) / len(pi[0])

    avg_dist, _ = count_max_dist(data, pi)

    # 数值防护：零链解分母 clamp 到 1，避免 0/0（无效解随后统一标记）
    avg_dist = avg_dist / max(float(num_ssl.sum()), 1.0)

    # 为了归一化avg_num_ssl, 需要知道全选节点时的avg_num_ssl是多少
    # 将pi改成元素全为1
    pi_all_1 = [torch.ones_like(pi[i].clone().detach()) for i in range(4)]
    idx_target_1, idx_see_1, idx_command_1, idx_attack_1 = torch.nonzero(pi_all_1[0]).squeeze(-1), \
        torch.nonzero(pi_all_1[1]).squeeze(-1), torch.nonzero(pi_all_1[2]).squeeze(-1), \
        torch.nonzero(pi_all_1[3]).squeeze(-1)
    adj_target_see_1 = adj_target_see[idx_target_1.tolist(), :][:, idx_see_1.tolist()]
    adj_see_command_1 = adj_see_command[idx_see_1.tolist(), :][:, idx_command_1.tolist()]
    adj_command_attack_1 = adj_command_attack[idx_command_1.tolist(), :][:, idx_attack_1.tolist()]
    adj_attack_target_1 = adj_attack_target[idx_attack_1.tolist(), :][:, idx_target_1.tolist()]
    num_matrix_1 = adj_target_see_1.matmul(adj_see_command_1).matmul(adj_command_attack_1).matmul(adj_attack_target_1)
    num_ssl_1 = torch.diag(num_matrix_1)
    avg_num_ssl_1 = num_ssl_1.mean()

    # 为了归一化avg_ssl_time, 需要知道全选节点时的最长SSL时间是多少
    _, max_ssl_dist = count_max_dist(data, pi_all_1)

    # 计算网络中各个所选节点的度（只管我方装备，不管target）
    see_degree = torch.count_nonzero(adj_see_command_, dim=1) + torch.count_nonzero(adj_target_see_, dim=0)
    command_degree = torch.count_nonzero(adj_command_attack_, dim=1) + torch.count_nonzero(adj_see_command_, dim=0)
    attack_degree = torch.count_nonzero(adj_attack_target_, dim=1) + torch.count_nonzero(adj_command_attack_, dim=0)
    try:
        max_degree = max(see_degree.max() if torch.numel(see_degree) else 0,
                         command_degree.max() if torch.numel(command_degree) else 0,
                         attack_degree.max() if torch.numel(attack_degree) else 0)
    except:
        max_degree = 0

    # 1. 敏捷性agility：平均ss链长度
    agility = torch.tensor(avg_dist / max(float(max_ssl_dist), 1e-9)).to(num_ssl.device)  # 归一化计算全选点时的最长SSL长度，clamp 防除零
    # 2. 数量quantity：节点数量占比
    quantity = torch.tensor(num_nodes / data.num_nodes).to(num_ssl.device)
    # 3. 有效性validity：任务完成
    validity = torch.tensor(completeness).to(num_ssl.device)
    # 4. 冗余性redundancy：每个敌方目标的ss链数量的均值
    redundancy = torch.tensor(avg_num_ssl.clone().detach() / max(float(avg_num_ssl_1.clone().detach()), 1e-9)).to(num_ssl.device)  # 归一化通过计算出全选点时的SSL数量，clamp 防除零
    # 5. 风险性risk：min max {SSW中各个节点的度}
    # Empty selections produce Python integer 0 above; normalize through a
    # tensor so the zero-chain boundary follows the same scalar path.
    risk = torch.as_tensor(max_degree, dtype=torch.float32, device=num_ssl.device) / data.num_nodes

    # 最小化cost： 最大化任务完成度，最小化节点数量，最小化最长SSL长度，最大化冗余性，最小化风险性
    result = 0.2 * (1 - validity.clone().detach()) + 0.2 * quantity.clone().detach() + 0.2 * agility.clone().detach() + 0.2 * (1 - redundancy.clone().detach()) + 0.2 * risk.clone().detach()
    result = result.clone().detach() * 10


    if aggregation=='ga':  # GA的情况
        if pref == 5:  # 这里是特殊情况，GA下pref表示目标数量
            obj1 = quantity
            obj2 = agility
            obj3 = 1 - redundancy
            obj4 = 1 - validity
            obj5 = risk
        elif pref == 3:
            obj1 = ((1 - validity) + quantity) / 2
            obj2 = ((1 - validity) + agility) / 2
            obj3 = ((1 - validity) + (1 - redundancy)) / 2
            obj4 = None
            obj5 = None
        return result, obj1, obj2, obj3, obj4, obj5
    else:
        # 下面针对多目标情况下的cost计算
        if pref.shape[-1] == 3:
            obj1 = ((1 - validity) + quantity) / 2
            obj2 = ((1 - validity) + agility) / 2
            obj3 = ((1 - validity) + (1 - redundancy)) / 2
            obj4 = None
            obj5 = None
            if aggregation=='tch':
                result_MO = max(pref[0, 0] * obj1, pref[0, 1] * obj2, pref[0, 2] * obj3)
            elif aggregation == 'ws':
                result_MO = pref[0, 0] * obj1 + pref[0, 1] * obj2 + pref[0, 2] * obj3
        elif pref.shape[-1] == 5:
            obj1 = quantity
            obj2 = agility
            obj3 = 1 - redundancy
            obj4 = 1 - validity
            obj5 = risk
            if aggregation == 'tch':
                result_MO = max(pref[0, 0] * obj1, pref[0, 1] * obj2, pref[0, 2] * obj3, pref[0, 3] * obj4,
                                pref[0, 4] * obj5)
            elif aggregation == 'ws':
                result_MO = pref[0, 0] * obj1 + pref[0, 1] * obj2 + pref[0, 2] * obj3 + pref[0, 3] * obj4 + pref[0, 4] * obj5
        result_MO[completeness == 0] = 100.0

        # 无效解（零杀伤链）统一标记：所有目标值置 NaN，供测试流程过滤（GA 分支不经过此处，保持原行为）
        if completeness == 0:
            nan_t = torch.tensor(float("nan")).to(num_ssl.device)
            obj1, obj2, obj3 = nan_t, nan_t, nan_t
            if pref.shape[-1] == 5:
                obj4, obj5 = nan_t, nan_t

        return result_MO, obj1, obj2, obj3, obj4, obj5


