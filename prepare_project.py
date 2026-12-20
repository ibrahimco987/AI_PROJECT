"""Verify the supplied city and save its semester extension without regenerating files."""

import hashlib
import json
from pathlib import Path

import numpy as np

from instructor.project_instance import make_instance, make_project_extension
from src.evaluation.stamping import output_label


def prepare():
    root = Path(__file__).resolve().parent
    label = output_label(False)
    config = root / "config"
    members = json.loads((config / "members.json").read_text(encoding="utf-8-sig"))
    ids = [cms for _, cms in members]
    original = json.loads((config / "instance.json").read_text(encoding="utf-8-sig"))
    metadata, grid = make_instance(ids)
    # The generator returns tuples while JSON uses arrays.
    if json.loads(json.dumps(metadata)) != original:
        raise ValueError("The supplied city metadata differs from the generated city")
    grid_file = config / f"grid_{metadata['instance_id']}.npy"
    if not np.array_equal(grid, np.load(grid_file, allow_pickle=False)):
        raise ValueError("The supplied grid differs from the generated city")
    result = {
        "stamp": label,
        "instance_id": metadata["instance_id"],
        "grid_sha256": hashlib.sha256(grid_file.read_bytes()).hexdigest(),
        "project_extension": make_project_extension(ids),
    }
    target = config / "project.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(label)
    print(f"Verified city {metadata['instance_id']}. Saved semester settings to {target}")
    print(json.dumps(result["project_extension"], indent=2))


if __name__ == "__main__":
    prepare()
