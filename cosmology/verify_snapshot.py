"""Verify the checkout and prepare the original Pantheon+ matrix offline."""
from hashlib import sha256
from pathlib import Path
import lzma
import sys

ROOT = Path(__file__).resolve().parents[1]
COV = ROOT / "cosmology/data/pantheon/Pantheon+SH0ES_STAT+SYS.cov"


def entries(manifest):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or Path(name).is_absolute():
            raise ValueError(f"Invalid path in {manifest.name}: {name}")
        yield path, digest


def verify(manifest):
    count = 0
    for path, digest in entries(manifest):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")
        count += 1
    if not count:
        raise ValueError(f"Empty manifest: {manifest}")
    print(f"PASS  {manifest.name}  ({count} entries)")


def main():
    verify(ROOT / "SHA256SUMS.txt")
    tests = ROOT / "cosmology/tests"
    if not COV.exists():
        digest = dict(entries(tests / "sprint2.sha256"))[COV]
        raw = lzma.decompress(COV.with_suffix(".cov.xz").read_bytes())
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Pantheon+ decompression failed the original SHA-256 check")
        with COV.open("xb") as target:
            target.write(raw)
        print(f"Restored  {COV.name}  ({len(raw)} bytes)")
    for sprint in range(4):
        verify(tests / f"sprint{sprint}.sha256")
    verify(tests / "paper2.sha256")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, lzma.LZMAError) as error:
        sys.exit(f"FAIL  {error}")
