#!/usr/bin/env python3
"""Group time-series files into folders named by their prefix before the timestamp."""

import argparse
import re
from pathlib import Path

FILENAME_PATTERN = re.compile(r"(?P<prefix>.+)_[0-9]+d[0-9]+h[0-9]+m(?P<extension>\.[^.]+)")


def organize_files(directory: Path, *, dry_run: bool = False) -> None:
    """Move matching files directly in directory; leave existing subfolders alone."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    moves = []
    skipped = 0
    for source in sorted(directory.iterdir()):
        if not source.is_file():
            continue
        match = FILENAME_PATTERN.fullmatch(source.name)
        if match is None:
            print(f"Skipping unmatched file: {source.name}")
            skipped += 1
            continue
        destination = directory / match["prefix"] / source.name
        # Check all destinations before moving any files.
        if destination.parent.exists() and not destination.parent.is_dir():
            raise FileExistsError(f"Folder path is occupied by a file: {destination.parent}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to overwrite: {destination}")
        moves.append((source, destination))

    for source, destination in moves:
        if not dry_run:
            destination.parent.mkdir(exist_ok=True)
            source.rename(destination)
        print(f"{'Would move' if dry_run else 'Moved'}: {source} -> {destination}")

    folders = len({destination.parent for _, destination in moves})
    action = "Would move" if dry_run else "Moved"
    print(f"{action} {len(moves)} file(s) into {folders} folder(s); skipped {skipped} file(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Folder containing files to organize (default: data next to this script).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview moves without changing files."
    )
    args = parser.parse_args()
    try:
        organize_files(args.directory, dry_run=args.dry_run)
    except OSError as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
