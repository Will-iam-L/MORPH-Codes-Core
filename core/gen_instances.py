"""Generate the synthetic KWCP test instances used in the paper.

Node composition for the three sizes (target / see / command / attack):
50 -> 5 / 15 / 10 / 20, 100 -> 10 / 30 / 20 / 40, 200 -> 20 / 60 / 40 / 80.
Every instance is produced by ``problem.create_data`` with the documented
feature distributions (coordinates in [0.5, 1) for targets, [0, 0.5) for attack
positions, preparation times on {0.1, ..., 0.9}, attack speed in [0.1, 0.5)) and
independent Bernoulli(0.5) typed edges.  The helper is therefore a thin driver
around the released evaluator module: it adds seeding, directory layout and a
manifest, nothing else.

Instances are written as PyG ``HeteroData`` pickles so that the exact graph seen
by the evaluator can be reloaded and re-checked::

    python gen_instances.py --out test_data --per-size 10 --seed 20261010

The paper uses ``--per-size 10`` for the main comparison, with per-instance
seeds ``20261010 + 100 * size + index`` (see the manifest written next to the
pickles).  Only project-generated files are serialised here.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

import problem

COMPOSITION = {
    50: dict(num_target=5, num_see=15, num_command=10, num_attack=20),
    100: dict(num_target=10, num_see=30, num_command=20, num_attack=40),
    200: dict(num_target=20, num_see=60, num_command=40, num_attack=80),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(size, seed):
    random_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    try:
        np.random.seed(seed)
        torch.manual_seed(seed)
        data = problem.create_data(**COMPOSITION[size])
    finally:
        np.random.set_state(random_state)
        torch.set_rng_state(torch_state)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="test_data", help="output directory")
    parser.add_argument("--sizes", default="50,100,200")
    parser.add_argument("--per-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261010)
    args = parser.parse_args()

    root = Path(args.out)
    records = []
    for size in [int(s) for s in args.sizes.split(",") if s.strip()]:
        if size not in COMPOSITION:
            raise SystemExit("unsupported size %d (choose from %s)" % (size, sorted(COMPOSITION)))
        for index in range(args.per_size):
            seed = args.seed + 100 * size + index
            data = build(size, seed)
            path = root / ("test_file_node%d" % size) / ("test-%d.pkl" % index)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump(data, stream, protocol=4)
            records.append({
                "path": str(path).replace("\\", "/"),
                "size": size,
                "index": index,
                "seed": seed,
                "sha256": sha256(path),
                "nodes": {t: int(len(data[t].x)) for t in data.node_types},
                "edges": {"|".join(et): int(data[et].edge_index.shape[1])
                          for et in data.edge_types},
            })
            print("wrote %s (%d nodes)" % (path, sum(len(data[t].x) for t in data.node_types)))

    manifest = root / "manifest_generated_instances.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generator_sha256": sha256(Path(__file__)),
        "problem_sha256": sha256(Path(problem.__file__)),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "instances": records,
    }, indent=2), encoding="utf-8")
    print("manifest:", manifest)


if __name__ == "__main__":
    main()
