"""Pantheon+ unbinned cosmology sample, without the SH0ES calibration likelihood.

Source: https://github.com/PantheonPlusSH0ES/DataRelease
Brout et al. (2022), https://arxiv.org/abs/2202.04077.
Cut and distance convention: Pantheon+_Data/5_COSMOLOGY/cosmosis_likelihoods/
Pantheon+_only_cosmosis_likelihood.py at the same commit as the data.

Use D_L = (1 + zhel) D_M(z) with z = zHD and compare m_b_corr to
5 log10(D_L/Mpc) + 25 + M_B. Repeated light curves remain separate rows.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data" / "pantheon"
COMMIT = "82af1443540fa9e046c317545c9b93cbbad573f8"
BASE = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/"
        + COMMIT + "/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/")
DATA_FILE = "Pantheon+SH0ES.dat"
COV_FILE = "Pantheon+SH0ES_STAT+SYS.cov"
SHA256 = {
    DATA_FILE: "1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8",
    COV_FILE: "abf806d966485e64afdb359c87bffc0ecc00d05eff0a31ced66f247385df0fdc",
}


@dataclass(frozen=True)
class Pantheon:
    z: np.ndarray
    zhel: np.ndarray
    mag: np.ndarray
    cov: np.ndarray


def _check(name, raw):
    if sha256(raw).hexdigest() != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return raw


def fetch_pantheon(directory=DATA_DIR):
    """Explicit network access only. Preserve existing files and fail on mismatch."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in SHA256:
        path = directory / name
        if path.exists():
            _check(name, path.read_bytes())
        else:
            with urlopen(BASE + quote(name), timeout=120) as stream:
                raw = _check(name, stream.read())
            with path.open("xb") as target:
                target.write(raw)


def load_pantheon(directory=DATA_DIR):
    """Read both verified files. Apply zHD > 0.01 to both covariance axes."""
    root = Path(directory)
    src = BytesIO(_check(DATA_FILE, (root / DATA_FILE).read_bytes()))
    names = src.readline().decode("ascii").split()
    cols = [names.index(k) for k in ("zHD", "zHEL", "m_b_corr")]
    z, zhel, mag = np.loadtxt(src, usecols=cols, unpack=True)
    raw = _check(COV_FILE, (root / COV_FILE).read_bytes())
    order, body = raw.split(b"\n", 1)
    n = int(order)
    keep = z > .01
    if n != 1701 or len(z) != n or keep.sum() != 1590:
        raise ValueError("Unexpected Pantheon+ input dimensions")
    cov = np.fromstring(body, sep=" ").reshape(n, n)[np.ix_(keep, keep)]
    if not all(np.isfinite(a).all() for a in (z, zhel, mag, cov)):
        raise ValueError("Nonfinite Pantheon+ entries")
    # The full release has roundoff asymmetries only in excluded rows.
    # After the official cut the matrix is exactly symmetric as supplied.
    if not np.array_equal(cov, cov.T):
        raise ValueError("Unexpected Pantheon+ covariance asymmetry")
    np.linalg.cholesky(cov)
    data = Pantheon(z[keep], zhel[keep], mag[keep], cov)
    for array in (data.z, data.zhel, data.mag, data.cov):
        array.setflags(write=False)
    return data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing release files")
    if parser.parse_args().fetch:
        fetch_pantheon()
    sample = load_pantheon()
    for name, digest in SHA256.items():
        print(digest, name)
    print("Pantheon+ zHD > 0.01", len(sample.z), "light curves", sample.cov.shape)
