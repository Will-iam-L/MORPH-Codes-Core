# Codes-Core — reference implementation of MORPH for heterogeneous kill-web construction

This folder is the **review / reproducibility subset** of the code base behind the paper
*MORPH: preference-conditioned heterogeneous graph learning for multi-objective kill-web
construction*. It contains the parts that define the method and the benchmark protocol:

* the heterogeneous policy (HGT encoder, preference hyper-network, staged decoder, optional value head),
* the **canonical evaluator** that defines the five objectives and the feasibility rules,
* the training loop (REINFORCE with a group-relative baseline),
* the planning/inference entry point,
* the synthetic instance generators used for the reported experiments,
* the chain-minimality (CMD) refinement utilities.

It is intentionally **not** the full experiment harness: the ablation drivers, baseline
re-implementations (PSL/NHDE variants), the search-grid used for the evolutionary comparison,
the analysis/plotting scripts, the trained checkpoints and the raw result archives are not
included. Nothing here was trained on, or derived from, third-party data.

---

## 1. Environment

The numbers in the paper were produced with:

| component | version |
|---|---|
| Python | 3.8.5 |
| PyTorch | 1.9.1+cu111 (CUDA 11.1); CPU-only works |
| PyTorch Geometric | 2.0.4 |
| NumPy | 1.24.4 |
| pandas | 1.5.3 |
| pymoo | 0.6.1.1 (`HV` indicator only) |
| tqdm | 4.50.2 |

Install with `pip install -r requirements.txt` (adjust the CUDA wheel to your platform).

## 2. Layout

```
Codes-Core/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                 reference hyper-parameter sets (documentation only)
└── core/
    ├── policy.py            MORPHPolicy: HGT/GAT encoder, preference conditioning,
    │                        preference-conditioned type heads, staged sampling masks,
    │                        optional value head; Das–Dennis preference grid
    ├── problem.py           canonical evaluator: instance factory + the five objectives,
    │                        normalisation, feasibility and Tchebycheff aggregation
    ├── chain_decoder.py     staged decoding primitives (type order, masks, closed loops)
    ├── fast_eval.py         vectorised screening used by CMD
    ├── train_morph.py       REINFORCE trainer with group-relative baseline (+ optional critic)
    ├── plan.py              inference: Das–Dennis grid × best-of-K, writes a Pareto set
    ├── gen_instances.py     main-protocol instantiation (50/100/200 nodes)
    ├── prepare_data.py      the three instance families (main / edge-density / structured)
    │                        with a SHA-256 manifest
    ├── refine_chain.py      CMD: chain-minimality refinement of a plan
    ├── gen_cmd_pairs.py     CMD training-data generation (node-level edit labels)
    ├── instances.py         instance paths, safe JSON writing, pickle loading
    └── utils/               small helpers (device moves, lexsort, logging)
```

All modules import each other flatly (`from problem import ...`), so run every command
**from inside `core/`** (or add `core/` to `PYTHONPATH`).

## 3. Quick start

```bash
cd core

# (1) main-protocol instances: 10 per size, seeds 20261010 + 100*size + index
python gen_instances.py --out ../data/test_data --sizes 50,100,200 --per-size 10 --seed 20261010

# (2) the three families with a verification manifest (main / density / structured)
python prepare_data.py --out-root ../data/revision_20261010

# (3) train a policy (defaults match the reported architecture)
python train_morph.py --num-objs 3 --encoder-type hgt --conditioning hyper \
    --mask-mode local --hidden 64 --heads 8 --layers 2 --group 8 --batch 64 \
    --epoch-size 12800 --epochs 10 --lr 1e-4 --critic-coef 1.0 \
    --seed 1234 --run-name morph_3obj_s1234 --output-dir ../runs --device cuda:0

# (4) plan on one frozen instance with the final checkpoint
python plan.py --checkpoint ../runs/morph_3obj_s1234_<timestamp>/epoch-9.pt \
    --data ../data/revision_20261010/main/test_file_node50/test-0.pkl \
    --objectives 3 --samples 8 --encoder-type hgt \
    --out ../runs/morph_k8_seed1234_node50/3objs/node-50/file-0-solutions.json

# (5, optional) chain-minimality refinement (CMD)
python gen_cmd_pairs.py --checkpoint ../runs/morph_3obj_s1234_<timestamp>/epoch-9.pt \
    --sizes 50,100 --files 0,1,2 --reference-root ../runs --out ../runs/cmd_pairs.jsonl
python refine_chain.py --checkpoint ../runs/morph_3obj_s1234_<timestamp>/epoch-9.pt \
    --size 50 --files 0,1,2 --reference-root ../runs --reference-tag morph_k8_seed1234 \
    --top-m 256 --rounds 2 --front-dir ../runs/cmd_front --out ../runs/cmd_report.json
```

`--critic-coef 0` (the default) disables the value head and the trainer then uses only the
group-relative baseline; a positive coefficient enables the auxiliary value network that the
reported models use.

### What each step is expected to produce

| step | output |
|---|---|
| `gen_instances.py` | `test_file_node{50,100,200}/test-<i>.pkl` (PyG `HeteroData`, protocol 4) + `manifest_generated_instances.json` |
| `prepare_data.py` | `main/` 30, `density-{0.2,0.35,0.5,0.65}/` 5 each, `structured/` 5, plus `manifest_revision_20261010.json` (SHA-256, node/edge counts, generator hashes) |
| `train_morph.py` | `<run>/epoch-<k>.pt`, `train_history.json`, `provenance.json` (source hashes, protocol id) |
| `plan.py` | JSON with `plans[]`, `front_size`, `hypervolume` (reference point `(1,1,1)`) |
| `refine_chain.py` | per-graph report with HV before/after refinement and the updated front |

## 4. Instance composition

Node counts per type (`target / see / command / attack`), matching Section 5 of the paper:

| total nodes | target | see | command | attack |
|---|---|---|---|---|
| 50 | 5 | 15 | 10 | 20 |
| 100 | 10 | 30 | 20 | 40 |
| 200 | 20 | 60 | 40 | 80 |

Targets are always selected; the policy chooses `see`, `attack` and `command` nodes.
Features, edge types and the feasibility rules are implemented in `problem.py`
(`create_data` / `create_dataset` / `count_max_dist` / `get_cost`).

## 5. Plan output schema

```json
{
  "instance": ".../test-0.pkl",
  "objectives": 3,
  "preferences": 105,
  "samples_per_preference": 8,
  "valid_plans": 105,
  "front_size": 37,
  "hypervolume": 0.61,
  "reference_point": [1.0, 1.0, 1.0],
  "plans": [{"preference": [0.5, 0.3, 0.2],
             "objectives": [0.42, 0.35, 0.28],
             "tchebycheff": 0.42,
             "valid": true}]
}
```

`refine_chain.py` and `gen_cmd_pairs.py` expect reference solutions for the *base* policy under
`--reference-root/<reference-tag>/3objs/node-<size>/file-<i>-solutions.json`, i.e. write the
`plan.py` output to exactly that layout (see step 4 above) when you want to run CMD.

## 6. Scope and known limits

* All instances are **synthetic**; the generator and its seeds are shipped so that every graph
  can be regenerated bit-for-bit and re-checked against the manifest.
* Timing statements in the paper separate GPU inference from single-core CPU search; the
  scripts here reproduce the protocols, not the timing bench (no wall-clock assertions).
* No trained checkpoints are shipped (`*.pt` is git-ignored): train locally or request them.
* The evolutionary baselines (NSGA-II/III, MOEA/D), the adapted PSL baseline, the ablation
  drivers and every analysis/plot script are deliberately excluded from this folder.
* `policy.py` keeps the historical module name `psl_v3` in its header comment; the class is
  `MORPHPolicy`. The shared-GAT encoder (`--encoder-type shared`) reproduces the ablation that
  removes relational parameters.

## 7. Sanity checks (verified on a CPU-only run)

```
policy (hidden 64, heads 8, layers 2, HGT, 3 objectives): 367,632 trainable parameters
                                                          401,041 with the value head
train_morph.py --epochs 1 --epoch-size 8 --batch 8 --group 2 --hidden 32 --heads 4 --layers 1
    -> "epoch 0 done in 0.4s mean_tch=0.1765"
plan.py (that 1-epoch smoke checkpoint, 15 preferences x 4 samples)
    -> "valid plans 15/15 | front 6 | HV 0.4361"
```

The last line is a pipeline check on an undertrained model, **not** a reported result.
