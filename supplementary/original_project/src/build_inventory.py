"""Create a read-only inventory of the D17 synthetic shot gathers."""

from __future__ import annotations

import csv
import re
from pathlib import Path


DATA_ROOT = Path("/home/cy/test/Forward_RTM")
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "tables" / "data_inventory.csv"
EXPECTED_BYTES = 501 * 20_000 * 4
FILE_NAME = "1source_seismogram.bin"
PATTERN = re.compile(r"^forward_output_(D17r?_[0-9]+)_model$")


def collect_inventory() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for directory in sorted(DATA_ROOT.glob("forward_output_*_model")):
        match = PATTERN.match(directory.name)
        if match is None:
            continue
        path = directory / FILE_NAME
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        rows.append(
            {
                "shot_id": match.group(1),
                "path": str(path),
                "exists": exists,
                "bytes": size,
                "expected_bytes": EXPECTED_BYTES,
                "shape": "501x20000" if size == EXPECTED_BYTES else "",
                "valid": exists and size == EXPECTED_BYTES,
            }
        )
    return rows


def main() -> None:
    rows = collect_inventory()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    valid_count = sum(bool(row["valid"]) for row in rows)
    print(f"扫描目录: {DATA_ROOT}")
    print(f"发现炮集: {len(rows)} 个")
    print(f"大小正确: {valid_count} 个")
    print(f"清单文件: {OUTPUT}")
    if valid_count != len(rows):
        print("警告: 存在缺失文件或文件大小不匹配，请先检查清单。")
    if len(rows) != 68 or valid_count != 68:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
