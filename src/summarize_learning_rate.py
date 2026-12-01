"""Summarize validation results from the learning-rate experiments."""

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = (
    ("0.01", PROJECT_ROOT / "results/logs/lr_0p01_training.csv"),
    ("0.001", PROJECT_ROOT / "results/logs/day12_formal_training.csv"),
    ("0.0001", PROJECT_ROOT / "results/logs/lr_0p0001_training.csv"),
)
OUTPUT = PROJECT_ROOT / "results/tables/learning_rate_comparison.csv"


def read_best(rate: str, path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"损失日志为空: {path}")
    best = min(rows, key=lambda row: float(row["val_mse"]))
    return {
        "learning_rate": rate,
        "best_epoch": best["epoch"],
        "best_val_mse": best["val_mse"],
        "final_train_mse": rows[-1]["train_mse"],
        "final_val_mse": rows[-1]["val_mse"],
        "epochs": str(len(rows)),
    }


def main() -> None:
    rows = sorted(
        (read_best(rate, path) for rate, path in EXPERIMENTS),
        key=lambda row: float(row["best_val_mse"]),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("按验证集MSE排序:")
    for row in rows:
        print(
            f"learning_rate={row['learning_rate']}, "
            f"best_epoch={row['best_epoch']}, "
            f"best_val_MSE={row['best_val_mse']}"
        )
    print("推荐学习率:", rows[0]["learning_rate"])
    print("推荐epoch:", rows[0]["best_epoch"])
    print("比较表:", OUTPUT)


if __name__ == "__main__":
    main()
