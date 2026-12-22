"""DESI DR2 Gaussian BAO consensus vector and covariance in D/r_d units.

DESI DR2 Results II, Table IV (https://arxiv.org/abs/2503.14738).
Exact input files from https://github.com/CobayaSampler/bao_data/tree/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2
Git blobs: mean 8aff444fdb42c0946342aa0011ab287eda097c4c
           cov  fd8e5697ab61379b07b52efb781ea6713417a4d9
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data"
MEAN_FILE = "desi_gaussian_bao_ALL_GCcomb_mean.txt"
COV_FILE = "desi_gaussian_bao_ALL_GCcomb_cov.txt"
SHA256 = {
    MEAN_FILE: "9ac154ab583ce759c0f7eef3c978c7c70a6ead2d18774caceadf1a350a640585",
    COV_FILE: "252a143274c8a07c78694c119617d36594f6d7965d00319ca611c6ffb886e509",
}


@dataclass(frozen=True)
class DesiBAO:
    """Full arrays in file order. Each label selection is sorted by redshift."""
    z: np.ndarray
    kind: np.ndarray
    mean: np.ndarray
    cov: np.ndarray

    def _index(self, label):
        idx = np.flatnonzero(self.kind == label)
        return idx[np.argsort(self.z[idx])]

    @property
    def radial(self):
        return self._index("DH_over_rs")

    @property
    def transverse(self):
        return self._index("DM_over_rs")

    @property
    def isotropic(self):
        return self._index("DV_over_rs")


def _verified(directory, filename):
    raw = (Path(directory) / filename).read_bytes()
    if sha256(raw).hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return BytesIO(raw)


def load_desi(directory=DATA_DIR):
    """Verify local bytes and preserve alignment between the vector and both covariance axes."""
    rows = np.loadtxt(_verified(directory, MEAN_FILE), dtype=str, skiprows=1)
    cov = np.loadtxt(_verified(directory, COV_FILE), dtype=float)
    if rows.shape != (13, 3) or cov.shape != (13, 13):
        raise ValueError("Invalid DESI DR2 array dimensions.")
    z, mean = rows[:, :2].astype(float).T
    data = DesiBAO(z, rows[:, 2].copy(), mean, cov)
    # The Ly-alpha pair is ordered H,M while the lower-z pairs are M,H.
    paired_z = [0.510, 0.706, 0.934, 1.321, 1.484, 2.330]
    if not (np.array_equal(z[data.isotropic], [0.295])
            and np.array_equal(z[data.radial], paired_z)
            and np.array_equal(z[data.transverse], paired_z)):
        raise ValueError("Unexpected DESI DR2 redshift/label pairs.")
    if not (np.isfinite(mean).all() and (mean > 0).all() and np.isfinite(cov).all()
            and np.array_equal(cov, cov.T)):
        raise ValueError("Invalid BAO distances or covariance.")
    np.linalg.cholesky(cov)
    for array in (data.z, data.mean, data.kind, data.cov):
        array.setflags(write=False)
    return data
