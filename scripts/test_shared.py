"""Focused checks for the shared-only format and the client-side scorer."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shared_checkpoint import load_shared, predict


class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load_shared("net6a", 0)
        cls.u = np.linspace(0.13, 0.49, 20)

    def test_anchored_prediction(self):
        j, k, a = 67, 3, -0.4
        m, u = self.server, self.u
        s = m["S"][j]
        value = predict(m, j, k, u, a)
        expected = (m["mu"] + a + m["b"][j] + m["c"][k]
                    + np.dot(s, u) + np.dot(u*s, m["tau"][k])
                    + np.dot(m["P"][k], u) + np.dot(m["Q"][k], s))
        self.assertAlmostEqual(value, expected, places=12)

    def test_bad_inputs(self):
        for j, k in ((0, 1), (1, 0), (3, 8), (17369, 1), (1.5, 2), (True, 2)):
            with self.assertRaises(ValueError):
                predict(self.server, j, k, self.u, 0)
        for u, a in ((self.u[:19], 0), (self.u[None, :], 0),
                     (np.full(20, np.nan), 0), (self.u, np.inf)):
            with self.assertRaises(ValueError):
                predict(self.server, 1, 1, u, a)
        for ds, f in (("unknown", 0), ("net6a", -1), ("net6a", 5)):
            with self.assertRaises(ValueError):
                load_shared(ds, f)

    def test_payload_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "net6a_f0.npz"
            for change in ({"U": self.u}, {"a": np.array(1.)}, {"c": np.full(8, np.nan)},
                           {"S": self.server["S"].T}, {"P": self.server["P"].astype("f4")}):
                np.savez(file, **{**self.server, **change})
                with self.assertRaises(ValueError):
                    load_shared("net6a", 0, root, verify=False)

    def test_digest_check(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "net6a_f0.npz"
            np.savez(file, **self.server)
            info = {"bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            (root / "manifest.json").write_text(json.dumps({"files": {file.name: info}}))
            load_shared("net6a", 0, root)
            with file.open("r+b") as f:
                f.seek(15)
                old = f.read(1)[0]
                f.seek(15)
                f.write(bytes([old ^ 1]))
            with self.assertRaises(ValueError):
                load_shared("net6a", 0, root)


if __name__ == "__main__":
    unittest.main()
