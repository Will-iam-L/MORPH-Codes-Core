"""Dataset loading and safe path helpers (no plotting/test helpers)."""
import json
import os
import pickle

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def load_instance(data_dir, size, index):
    """Load a project-generated local pickle from an explicit test directory."""
    if data_dir is None:
        return instance_data(size, index)
    path = validated_path(os.path.join(data_dir, "test-%d.pkl" % index))
    with open(path, "rb") as stream:
        return pickle.load(stream)


def instance_path(data_dir, size, index):
    directory = data_dir or os.path.join("test_data", "test_file_node%d" % size)
    return validated_path(os.path.join(directory, "test-%d.pkl" % index))


def instance_path(data_dir, size, index):
    directory = data_dir or os.path.join("test_data", "test_file_node%d" % size)
    return validated_path(os.path.join(directory, "test-%d.pkl" % index))


def validated_path(rel_path):
    """Resolve a path against the code root; absolute paths are used as given.

    Relative paths are interpreted relative to this directory so that every
    command can be run from the project root, while an explicit absolute path is
    honoured (useful when instances or checkpoints live on another disk).
    """
    return os.path.abspath(rel_path if os.path.isabs(rel_path)
                           else os.path.join(REPO_ROOT, rel_path))


def safe_write_json(rel_path, obj):
    p = validated_path(rel_path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    return p
