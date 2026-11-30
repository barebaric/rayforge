"""Verify that the source distribution ships the complete test suite.

The PyPI sdist is built with setuptools, which only includes files that
are listed in MANIFEST.in. This script builds the sdist, checks that every
tracked test file is present in it, and collects the tests from the
extracted tree so missing fixtures or helpers fail the release build.
"""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_PATHS = ["tests", "conftest.py"]


def build_sdist(output_dir: Path) -> Path:
    """Build a sdist into ``output_dir`` and return its path."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--outdir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    sdists = list(output_dir.glob("*.tar.gz"))
    if len(sdists) != 1:
        raise SystemExit(f"expected one sdist, found {len(sdists)}")
    return sdists[0]


def tracked_test_files() -> list[str]:
    """Return the test files that must be part of the sdist."""
    result = subprocess.run(
        ["git", "ls-files", *TEST_PATHS],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.splitlines()


def sdist_files(sdist: Path) -> set[str]:
    """Return the member paths of ``sdist`` without the root directory."""
    with tarfile.open(sdist) as archive:
        names = {"/".join(name.split("/")[1:]) for name in archive.getnames()}
    return names


def extract(sdist: Path, destination: Path) -> Path:
    """Extract ``sdist`` and return the distribution's root directory."""
    with tarfile.open(sdist) as archive:
        if sys.version_info >= (3, 12):
            archive.extractall(destination, filter="data")
        else:
            archive.extractall(destination)
    roots = [path for path in destination.iterdir() if path.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f"expected one sdist root, found {len(roots)}")
    return roots[0]


def collect_tests(root: Path) -> None:
    """Collect the tests from the extracted sdist."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit("could not collect the sdist test suite")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sdist = build_sdist(tmp_path)
        present = sdist_files(sdist)
        missing = [
            path for path in tracked_test_files() if path not in present
        ]
        if missing:
            print("Missing test files in the sdist:", file=sys.stderr)
            for path in missing:
                print(f"  {path}", file=sys.stderr)
            return 1
        collect_tests(extract(sdist, tmp_path / "extracted"))
    print("sdist test suite verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
