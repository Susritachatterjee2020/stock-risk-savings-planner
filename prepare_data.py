"""Build the whole dataset from scratch, in order. Takes about two minutes the first time.

python prepare_data.py             use cached downloads where possible
python prepare_data.py --refresh   download everything again
"""
import argparse
import subprocess
import sys
import time

STEPS = [
    ("Download, check and combine prices, economic data and company details", ["pipeline"]),
    ("Build the clean monthly table for the models", ["pipeline.monthly_dataset"]),
    ("Build the stock risk groups for the app", ["pipeline.risk_model"]),
]
REFRESH = ["--refresh", "--refresh-universe", "--refresh-details", "--refresh-macro"]


def main() -> None:
    p = argparse.ArgumentParser(description="Build the whole dataset")
    p.add_argument("--refresh", action="store_true", help="download everything again")
    refresh = p.parse_args().refresh
    for i, (what, module) in enumerate(STEPS, 1):
        print(f"\n=== Step {i} of {len(STEPS)}: {what} ===", flush=True)
        start = time.time()
        extra = REFRESH if refresh and i == 1 else []
        if subprocess.run([sys.executable, "-m", *module, *extra]).returncode:
            sys.exit(f"Step {i} failed, so the later steps were not run.")
        print(f"Done in {time.time() - start:.0f} seconds")
    print("\nThe dataset is in the data folder. Next: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
