"""Freeze the extended synthetic instances used in the revision experiments.

Three families are generated, matching the paper's protocol:

* ``main``      - 10 instances per size (50/100/200) with Bernoulli(0.5) edges,
                  seeds ``20261010 + 100 * size + index``;
* ``density``   - 100-node instances at edge probability 0.2 / 0.35 / 0.5 / 0.65,
                  five instances each;
* ``structured``- 100-node instances whose edges come from a latent-geometric
                  distance threshold rather than independent coin flips.

The structured family uses synthetic latent positions; it is *not* real data.
Files are written with mode ``xb`` so an existing instance is never overwritten,
and a manifest with per-file hashes is refreshed after every new pickle.
"""
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch

import problem

RELATIONS = (("target", "see"), ("target", "attack"),
             ("command", "see"), ("command", "attack"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_graph(size, seed, probability=0.5, structured=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = problem.create_data(size // 10, size * 4 // 10,
                               size * 2 // 10, size * 3 // 10)
    positions = None
    if structured or probability != 0.5:
        rng = np.random.RandomState(seed + 1000000)
        if structured:
            positions = {t: rng.rand(len(data[t].x), 2) for t in data.node_types}
        for source, target in RELATIONS:
            shape = (len(data[source].x), len(data[target].x))
            if structured:
                distances = np.linalg.norm(positions[source][:, None, :] -
                                           positions[target][None, :, :], axis=-1)
                # Approximate density 0.5, calibrated per relation without
                # adding edges after inspecting objective values or feasibility.
                mask = distances <= np.quantile(distances, probability)
            else:
                mask = rng.rand(*shape) < probability
            edges = torch.tensor(np.stack(np.where(mask)), dtype=torch.long)
            data[source, "to", target].edge_index = edges
            data[target, "to", source].edge_index = edges.flip(0)
    return data, positions


def specs(prefix):
    for size in (50, 100, 200):
        for index in range(10):
            yield (f"{prefix}/main/test_file_node{size}/test-{index}.pkl", size,
                   index, 20261010 + size * 100 + index, 0.5, False, "main-extension")
    for probability in (0.2, 0.35, 0.5, 0.65):
        for index in range(5):
            yield (f"{prefix}/density-{probability}/test-{index}.pkl",
                   100, index, 30261010 + index, probability, False, "density")
    for index in range(5):
        yield (f"{prefix}/structured/test-{index}.pkl", 100,
               index, 40261010 + index, 0.5, True, "latent-geometric")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="test_data/revision_20261010")
    parser.add_argument("--manifest", default=None,
                        help="defaults to <out-root>/manifest_revision_20261010.json")
    args = parser.parse_args()
    root = Path(args.out_root)
    manifest = Path(args.manifest) if args.manifest else root / "manifest_revision_20261010.json"

    records = []
    old = {}
    if manifest.exists():
        old = {r["path"]: r for r in json.loads(manifest.read_text(encoding="utf-8"))["instances"]}
    for relpath, size, index, seed, probability, structured, family in specs(args.out_root):
        path = Path(relpath)
        if path.exists():
            if relpath not in old or sha256(path) != old[relpath]["sha256"]:
                raise RuntimeError(f"Refusing to overwrite untracked or changed instance: {path}")
            records.append(old[relpath])
            continue
        data, positions = make_graph(size, seed, probability, structured)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            pickle.dump(data, stream, protocol=4)
        record = {"path": relpath, "size": size, "index": index, "seed": seed,
                  "family": family, "edge_probability": probability,
                  "sha256": sha256(path),
                  "nodes": {t: len(data[t].x) for t in data.node_types},
                  "edges": {"|".join(et): int(data[et].edge_index.shape[1]) for et in data.edge_types},
                  "latent_positions": None if positions is None else
                      {t: p.tolist() for t, p in positions.items()}}
        records.append(record)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"schema_version": 1, "instances": records,
                                        "generator_sha256": sha256(Path(__file__)),
                                        "problem_sha256": sha256(problem.__file__),
                                        "torch": torch.__version__, "numpy": np.__version__},
                                       indent=2), encoding="utf-8")
    print(f"Frozen {len(records)} instances; manifest at {manifest}")


if __name__ == "__main__":
    main()
