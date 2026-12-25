"""Load a TAFTF server snapshot and score a target using matching local state."""
from pathlib import Path
import hashlib
import json
import numbers
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results/splits_manifest.json").read_text())["datasets"]
RANK = 20


def load_shared(dataset, fold, directory=ROOT / "checkpoints", *, verify=True):
    """Read a public snapshot (or a verified local re-export with verify=False)."""
    if dataset not in DATA or type(fold) is not int or not 0 <= fold <= 4:
        raise ValueError("Expected a registered dataset and fold 0 through 4")
    directory = Path(directory)
    name = f"{dataset}_f{fold}.npz"
    path = directory / name
    ds = DATA[dataset]
    ns, nt = ds["max_s"] + 1, ds["max_t"] + 1
    shapes = {"mu": (), "S": (ns, RANK), "b": (ns,), "tau": (nt, RANK),
              "P": (nt, RANK), "Q": (nt, RANK), "c": (nt,)}
    if verify:
        item = json.loads((directory / "manifest.json").read_text())["files"][name]
        if path.stat().st_size != item["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Integrity check failed for {name}")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if sorted(z.filename for z in members) != sorted(k + ".npy" for k in shapes):
            raise ValueError(f"Unexpected array list in {name}")
        for z in members:
            if z.file_size > 4096 + 8 * int(np.prod(shapes[z.filename[:-4]])):
                raise ValueError(f"Unexpected array size in {name}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in shapes}
    for key, shape in shapes.items():
        x = arrays[key]
        if x.dtype != np.dtype("<f8") or x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} in {name}")
    if not ds["min_v"] <= arrays["mu"].item() <= ds["max_v"]:
        raise ValueError("Training mean outside the network's weight range")
    return arrays


def predict(shared, target, slot, client_factor, client_bias):
    """Unclipped equation (3) for a single link, with one-based target and slot."""
    for i, field in ((target, "S"), (slot, "tau")):
        if isinstance(i, bool) or not isinstance(i, numbers.Integral) or not 1 <= i < len(shared[field]):
            raise ValueError(f"Out-of-range or invalid index for {field}")
    u = np.asarray(client_factor, dtype=np.float64)
    a = np.asarray(client_bias, dtype=np.float64)
    if u.shape != (RANK,) or a.shape != () or not np.all(np.isfinite(u)) or not np.isfinite(a):
        raise ValueError("Expected a finite rank-20 vector and a scalar bias")
    s = shared["S"][target]
    terms = u * s * (1.0 + shared["tau"][slot]) + u * shared["P"][slot] + s * shared["Q"][slot]
    value = (shared["mu"] + a + shared["b"][target] + shared["c"][slot]) + terms.sum()
    if not np.isfinite(value):
        raise ValueError("Nonfinite prediction")
    return float(value)
