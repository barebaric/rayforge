"""Clean up a pixi-diff JSON diff for the dependency update PR body.

``pixi-diff`` minimizes its JSON output: for changed packages it removes
the fields that are identical before and after. The markdown renderer
expects complete package records, so a package whose version did not
change is reported as ``unknown`` even though the lock files know the
version.

This script restores the missing versions from the lock files and drops
changes that leave the package version untouched, such as a rebuilt conda
package or a wheel selected for a different Python ABI. Those rows would
otherwise show bare build strings like ``gpl_hac98dcb_900`` that do not
belong in a dependency update summary.

The diff is read from stdin or the given file, and the cleaned JSON is
written to stdout.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ARCHIVE_SUFFIXES = (".conda", ".tar.bz2")


def package_location(data: dict) -> str | None:
    return data.get("pypi") or data.get("conda") or data.get("conda_source")


def load_records(path: Path) -> dict:
    with path.open() as handle:
        lock = yaml.safe_load(handle)
    records = {}
    for package in lock.get("packages", []):
        location = package_location(package)
        if location is not None:
            records[location] = package
    return records


def conda_version(location: str) -> str | None:
    filename = location.rsplit("/", 1)[-1]
    for suffix in ARCHIVE_SUFFIXES:
        filename = filename.removesuffix(suffix)
    parts = filename.split("-")
    if len(parts) < 3:
        return None
    return parts[-2]


def package_version(data: dict, records: dict) -> str | None:
    if "conda" in data:
        return conda_version(data["conda"])
    if "pypi" in data:
        record = records.get(data["pypi"], {})
        return record.get("version") or data.get("version")
    return data.get("version")


def restore_version(data: dict, records: dict) -> dict:
    if "pypi" not in data or data.get("version") is not None:
        return data
    record = records.get(data["pypi"], {})
    if record.get("version") is None:
        return data
    restored = dict(data)
    restored["version"] = record["version"]
    return restored


def is_version_change(entry: dict, before: dict, after: dict) -> bool:
    if entry.get("before") is None or entry.get("after") is None:
        return True
    old = package_version(entry["before"], before)
    new = package_version(entry["after"], after)
    if old is None or new is None:
        return True
    return old != new


def clean(diff: dict, before: dict, after: dict) -> dict:
    environments = {}
    for environment, platforms in diff["environment"].items():
        kept_platforms = {}
        for platform, packages in platforms.items():
            kept = []
            for entry in packages:
                if not is_version_change(entry, before, after):
                    continue
                if entry.get("before") is not None:
                    entry["before"] = restore_version(entry["before"], before)
                if entry.get("after") is not None:
                    entry["after"] = restore_version(entry["after"], after)
                kept.append(entry)
            if kept:
                kept_platforms[platform] = kept
        if kept_platforms:
            environments[environment] = kept_platforms
    return {"version": diff["version"], "environment": environments}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diff", nargs="?", default="-")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()

    if args.diff == "-":
        diff = json.load(sys.stdin)
    else:
        with open(args.diff) as handle:
            diff = json.load(handle)
    cleaned = clean(diff, load_records(args.before), load_records(args.after))
    json.dump(cleaned, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
