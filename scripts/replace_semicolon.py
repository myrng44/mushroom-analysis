"""Replace semicolons with commas in a large CSV file safely.

Creates a backup of the original file with `.bak` appended and writes the converted
output to a new file with `_commas.csv` suffix.

Usage (powershell):
    python .\scripts\replace_semicolon.py "..\\data\\secondary_data.csv"
"""
import sys
from pathlib import Path

def replace_semicolons(src_path: Path, keep_original: bool = True):
    if not src_path.exists():
        print(f"Source file not found: {src_path}")
        return 1

    dst_path = src_path.with_name(src_path.stem + "_commas" + src_path.suffix)
    backup_path = src_path.with_suffix(src_path.suffix + ".bak")

    # Create backup by copying so original remains if requested
    if keep_original:
        # copy content to backup without removing original
        with src_path.open("rb") as r, backup_path.open("wb") as b:
            for chunk in iter(lambda: r.read(8192), b""):
                b.write(chunk)
        print(f"Backup created (copy): {backup_path}")
        read_path = src_path
    else:
        # move original to backup (legacy behaviour)
        src_path.replace(backup_path)
        print(f"Backup created (moved): {backup_path}")
        read_path = backup_path

    # Open the file to read from (original or backup depending on keep_original)
    with read_path.open("r", encoding="utf-8", errors="replace") as r, \
         dst_path.open("w", encoding="utf-8") as w:
        for line in r:
            w.write(line.replace(";", ","))

    print(f"Converted file written: {dst_path}")
    return 0

if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description="Replace semicolons with commas in a CSV while optionally keeping the original file.")
    p.add_argument('src', help='Path to source CSV file')
    p.add_argument('--no-keep-original', dest='keep', action='store_false', help='Move original to .bak instead of copying (legacy behaviour)')
    args = p.parse_args()

    src = Path(args.src)
    sys.exit(replace_semicolons(src, keep_original=args.keep))
