"""REINFORCE training loop for MORPH (group baseline, optional critic).

The loop follows the protocol used for the paper: every distinct graph is
decoded ``--group`` times with one shared preference, the Tchebycheff cost of the
group mean is the baseline, and an optional critic replaces that baseline by a
state value.  A minimality term can be added to the advantage to pay for compact
plans.  Graphs are generated on the fly from ``problem.create_data`` so training
never depends on the test instances.

Example
-------
python train_morph.py --epochs 10 --epoch-size 1600 --group 8 --batch 64 \
    --encoder-type hgt --output-dir runs
"""
import argparse
import hashlib
import os
import random
import time

import numpy as np
import torch
from torch_geometric.data import Batch

import problem
from instances import REPO_ROOT, validated_path, safe_write_json
from policy import MORPHPolicy
from utils import move_to


def train(args, device):
    policy = MORPHPolicy(args.num_objs, args.hidden, args.heads, args.layers,
                       encoder_type=args.encoder_type, mask_mode=args.mask_mode,
                       use_critic=args.critic_coef > 0, conditioning=args.conditioning).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    opt_v = None
    if args.critic_coef > 0:
        opt_v = torch.optim.Adam(list(policy.value_fc1.parameters())
                                 + list(policy.value_fc2.parameters()), lr=args.critic_lr)
    if (args.group <= 0 or args.batch < args.group or args.epoch_size <= 0
            or args.batch % args.group or args.epoch_size % (args.batch // args.group)):
        raise ValueError('Batch must be divisible by group; epoch-size by distinct instances per step')
    run_dir_rel = os.path.join(args.output_dir,
                               "%s_%s" % (args.run_name, time.strftime("%Y%m%dT%H%M%S")))
    run_dir = validated_path(run_dir_rel)
    os.makedirs(run_dir, exist_ok=False)
    safe_write_json(os.path.join(run_dir_rel, 'provenance.json'), {
        'training_protocol': 'morph-reinforce-group-baseline',
        'encoder_type': args.encoder_type, 'mask_mode': args.mask_mode,
        'preference_distribution': 'normalized-independent-uniform',
        'preference_scope': 'one preference per distinct instance, shared within group',
        'distribution': {'target': 10, 'attack': 40, 'command': 20, 'see': 30,
                         'edge_probability': 0.5},
        'sources': {name: hashlib.sha256(open(os.path.join(REPO_ROOT, name), 'rb').read()).hexdigest()
                    for name in ('policy.py', 'problem.py', 'instances.py')},
        'args': vars(args), 'device': str(device),
        'versions': {'torch': torch.__version__, 'numpy': np.__version__},
    })
    history = []
    n_inst_per_step = max(1, args.batch // args.group)
    for epoch in range(args.epochs):
        t0 = time.time()
        ep_cost = []
        ep_v = []
        for step in range(max(1, args.epoch_size // n_inst_per_step)):
            insts = problem.create_dataset(nums=n_inst_per_step)
            graphs, prefs = [], []
            for g in insts:
                w = torch.rand(args.num_objs)
                w = w / w.sum()  # 与官方代码一致；不等同于单纯形均匀分布
                graphs += [g] * args.group
                prefs += [w] * args.group
            batch = Batch.from_data_list(graphs)
            pref = torch.stack(prefs).to(device)
            batch = move_to(batch, device)
            if args.critic_coef > 0:
                result, logp, action, value = policy(batch, pref, return_value=True)
                tch = result[0].float()  # get_cost 返回 double，critic 走 float32 图
                # critic 基线：同组内不再用均值，改用状态价值（detach 后不回传策略梯度）。
                # 零链解被评价器置为 100.0 硬惩罚：直接对它做 MSE 会让价值头爆炸
                # （实测 lr 1e-3/1e-4 都会把 value_mse 从 0.001 推到 9.7），因此
                # 离群样本既不进价值损失、也不贡献策略梯度；价值目标截断到 1.0。
                valid = tch < 99.0
                target = tch.clamp(max=1.0)
                adv = torch.where(valid, tch - value.detach(), torch.zeros_like(tch))
                if bool(valid.any()):
                    v_loss = torch.nn.functional.mse_loss(value[valid], target[valid].detach())
                else:
                    v_loss = torch.zeros((), device=tch.device)
            else:
                result, logp, action = policy(batch, pref)
                tch = result[0]
                adv = tch - tch.view(-1, args.group).mean(-1).repeat_interleave(args.group)
                v_loss = None
            if args.minimality_coef:
                # action 列表次序：(target, see, command, attack)；按 rollout 求选中比例，
                # 再在 POMO 组内中心化——只奖励"同组内更精简"，避免给所有样本加同一常数。
                n_roll = adv.numel()
                per = torch.zeros(n_roll, device=adv.device)
                cap_total = 0
                for idx in (1, 2, 3):
                    n_nodes = action[idx].numel() // n_roll
                    per = per + action[idx].view(n_roll, n_nodes).sum(1)
                    cap_total += n_nodes
                per = per / cap_total
                centered = per - per.view(-1, args.group).mean(-1).repeat_interleave(args.group)
                adv = adv + args.minimality_coef * centered
                sel_ratio = float(per.mean())
            else:
                sel_ratio = 0.0
            loss = (adv.detach() * logp).mean()
            if v_loss is not None:
                loss = loss + args.critic_coef * v_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite PSL training loss')
            opt.zero_grad()
            if opt_v is not None:
                opt_v.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            if opt_v is not None:
                opt_v.step()
            ep_cost.append(float(tch.mean()))
            if v_loss is not None:
                ep_v.append(float(v_loss))
            if step % 50 == 0:
                print("epoch %d step %d mean_tch %.4f sel %.3f%s"
                      % (epoch, step, float(tch.mean()), sel_ratio,
                         "" if v_loss is None else " v_mse %.5f" % float(v_loss)), flush=True)
        dt = time.time() - t0
        history.append({"epoch": epoch, "mean_tch": float(np.mean(ep_cost)), "seconds": dt,
                        'distinct_graphs': args.epoch_size,
                        'rollouts': args.epoch_size * args.group,
                        'critic_coef': args.critic_coef,
                        'value_mse': (float(np.mean(ep_v)) if ep_v else None),
                        'optimizer_updates': len(ep_cost)})
        print("epoch %d done in %.1fs mean_tch=%.4f" % (epoch, dt, history[-1]["mean_tch"]), flush=True)
        p = validated_path(os.path.join(run_dir_rel, "epoch-%d.pt" % epoch))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save({"model": policy.state_dict(), "args": vars(args),
                    'optimizer': opt.state_dict(), 'epoch': epoch,
                    'rng_state': torch.get_rng_state(), 'numpy_rng_state': np.random.get_state(),
                    'python_rng_state': random.getstate(),
                    'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                    'checkpoint_boundary': 'completed-epoch-psl-v3'}, p)
        safe_write_json(os.path.join(run_dir_rel, "train_history.json"), history)
    return run_dir_rel



def build_parser():
    ap = argparse.ArgumentParser(description="Train MORPH on generated graphs")
    ap.add_argument("--num-objs", type=int, default=3, choices=(3, 5))
    ap.add_argument("--encoder-type", default="hgt", choices=("shared", "relational", "hgt"))
    ap.add_argument("--conditioning", default="hyper", choices=("hyper", "concat", "shared"))
    ap.add_argument("--mask-mode", default="local", choices=("local", "closed"))
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--group", type=int, default=8, help="rollouts per distinct graph (K)")
    ap.add_argument("--batch", type=int, default=64, help="rollouts per optimisation step")
    ap.add_argument("--epoch-size", type=int, default=1600, help="distinct graphs per epoch")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-coef", type=float, default=0.0)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--minimality-coef", type=float, default=0.0)
    ap.add_argument("--logit-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--output-dir", default="runs")
    ap.add_argument("--run-name", default="morph")
    ap.add_argument("--device", default="auto")
    return ap


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available()
                          else (args.device if args.device != "auto" else "cpu"))
    run_dir = train(args, device)
    print("trained, run dir:", run_dir)


if __name__ == "__main__":
    main()
