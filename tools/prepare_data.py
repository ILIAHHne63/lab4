"""Собирает активную коллекцию и контрольные задачи."""

import io
import json
from pathlib import Path

import numpy as np

from data.prepare.catalog import CONTROL_CASES, LAB1_CASES
from data.prepare.collection import published_cases, published_wave_case, synthetic_cases
from data.prepare.original_fields import pendulum
from data.prepare.verified_cases import verified_cases


def pack_cases():
    arrays, metadata = {}, []
    synthetic_cases(arrays, metadata)
    published_cases(arrays, metadata)
    published_wave_case(arrays, metadata)
    pendulum(arrays, metadata)
    verified_cases(arrays, metadata)

    by_name = {case["name"]: case for case in metadata}
    selected = []
    selected_arrays = {}
    for group, catalog in (("lab1", LAB1_CASES), ("controls", CONTROL_CASES)):
        for name, title, description in catalog:
            selected.append(dict(by_name[name], title=title, description=description,
                                 group=group, normalize_context=True))
            for suffix in ("train_x", "train_y", "validation_x", "validation_y",
                           "test_x", "test_y", "frames"):
                key = f"{name}_{suffix}"
                if key in arrays:
                    selected_arrays[key] = arrays[key]

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **selected_arrays)
    return buffer.getvalue(), selected


if __name__ == "__main__":
    destination = Path(__file__).resolve().parents[1] / "data/prepared"
    blob, cases = pack_cases()
    (destination / "observations.npz").write_bytes(blob)
    (destination / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
