# configs/

Reference hyper-parameter sets. They are **documentation, not inputs**: the scripts in
`core/` are driven by command-line flags, so read a file and pass the keys you need.

| file | purpose |
|---|---|
| `paper_3obj.json` | architecture and optimiser settings of the reported 3-objective models |
| `smoke_cpu.json` | tiny CPU-only configuration, finishes in seconds; use it to verify an install |

Example (powershell/bash, from `core/`):

```bash
python train_morph.py --num-objs 3 --encoder-type hgt --conditioning hyper \
    --hidden 64 --heads 8 --layers 2 --group 8 --batch 64 \
    --epoch-size 1600 --epochs 10 --lr 1e-4 --critic-coef 0 \
    --seed 1234 --output-dir ../runs --run-name morph_3obj_s1234 --device cuda:0
```

The reported models use `critic-coef=0`, which trains with the group-mean baseline and no value
network. This setting yields 16,000 distinct graphs and 128,000 rollouts. A positive coefficient
enables the learned-critic ablation. Each run writes its effective configuration to
`provenance.json`.
