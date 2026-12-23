from pathlib import Path
import shutil
import kagglehub
import pandas as pd


RAW_DIR = Path("data/raw")
TARGET_CSV = RAW_DIR / "sensor.csv"
DATASET_SLUG = "nphantawee/pump-sensor-data"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if TARGET_CSV.exists():
        print(f"[SKIP] Already present: {TARGET_CSV.resolve()}")
    else:
        print(f"[DOWNLOAD] Fetching {DATASET_SLUG} via kagglehub...")
        cached_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
        matches = list(cached_dir.rglob("sensor.csv"))
        if not matches:
            raise FileNotFoundError(f"sensor.csv not found under {cached_dir}")
        shutil.copy2(matches[0], TARGET_CSV)
        print(f"[OK] Copied to {TARGET_CSV.resolve()}")

    size_mb = TARGET_CSV.stat().st_size / (1024 * 1024)
    sample = pd.read_csv(TARGET_CSV, nrows=5)
    with TARGET_CSV.open("rb") as f:
        row_count = sum(1 for _ in f) - 1  # exclude header

    print("\n--- Step 0 Verification ---")
    print(f"File size : {size_mb:.2f} MB")
    print(f"Data rows : {row_count:,}")
    print(f"Columns   : {len(sample.columns)} ({list(sample.columns[:5])} ... {list(sample.columns[-3:])})")


if __name__ == "__main__":
    main()