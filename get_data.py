"""Download the CORD-v2 receipts (validation and test, 100 each) into data/ (not in git).

CORD (Consolidated Receipt Dataset, Clova AI, CC BY 4.0) has photos of real receipts from Indonesian
shops and restaurants, each labelled with its items and totals. We use:
  validation  100 receipts, to build and tune the pipelines
  test        100 receipts, touched once at the end, for the reported numbers

Each receipt is saved as data/<split>/<n>.jpg plus data/<split>/<n>.json (its label).

Run it with:  uv run python get_data.py     (about 0.5 GB)
"""

import io
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
REPO = "naver-clova-ix/cord-v2"
FILES = {
    "validation": "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
    "test": "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
}


def main():
    for split, filename in FILES.items():
        # one parquet file per split: a table with an image column and a ground_truth column
        path = hf_hub_download(REPO, filename, repo_type="dataset", cache_dir=DATA / "hf_cache")
        table = pd.read_parquet(path)
        folder = DATA / split
        folder.mkdir(parents=True, exist_ok=True)
        for n, row in table.iterrows():
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            image.save(folder / f"{n:03d}.jpg", quality=95)
            # gt_parse holds the items and totals; the rest of the ground truth is word boxes
            label = json.loads(row["ground_truth"])["gt_parse"]
            (folder / f"{n:03d}.json").write_text(json.dumps(label, ensure_ascii=False, indent=1))
        print(f"{split}: {len(table)} receipts in {folder}")


if __name__ == "__main__":
    main()
