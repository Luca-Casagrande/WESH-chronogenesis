"""Run both parts of the DESI DR2 forecast, preserving each process and RNG."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    for module in ("test_sprint1_desi", "test_sprint1_extensions"):
        subprocess.run(
            [sys.executable, "-B", "-W", "error", "-u", "-m", f"cosmology.tests.{module}"],
            cwd=root, check=True,
        )


if __name__ == "__main__":
    main()
