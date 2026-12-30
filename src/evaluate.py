"""Run every extraction method over a split and score it field by field.

  uv run python -m src.evaluate validation     build and tune on these 100 receipts
  uv run python -m src.evaluate test           the reported numbers: run once, at the end
  uv run python -m src.evaluate validation vision     only some methods

Writes outputs/results/<split>_<method>.jsonl (every prediction with its scores) and <split>_summary.json.

Safe on a laptop:
- every receipt is saved as soon as it is done; a stopped run starts again where it stopped
- before each receipt, free RAM is checked: below MIN_FREE_RAM_GB the run saves and stops cleanly
  instead of pushing the machine into swap until it freezes
- one model on the GPU at a time: each method's model is unloaded before the next method starts, and
  there must be MIN_FREE_GPU_GB of GPU memory free before a model is loaded
- the Ollama model process slowly grows with each request: it is restarted when it passes MAX_OLLAMA_GB
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from src.extract import MODEL, extract, unload
from src.receipt import Receipt, load_split
from src.scoring import score, summarise

LAB = Path(__file__).resolve().parent.parent
RESULTS = LAB / "outputs" / "results"
METHODS = ["ocr", "vision", "hybrid"]
MIN_FREE_RAM_GB = 1.0
MIN_FREE_GPU_GB = 4.5  # the vision model with an 8k context takes about 4 GB
# the Ollama model process grows by ~50 MB per request (measured here: 1.5 GB -> 2.2 GB over 15 receipts);
# above this it is restarted, which frees that memory and changes no result (temperature 0)
MAX_OLLAMA_GB = 2.0


def free_ram_gb():
    """'MemAvailable' from Linux: memory that can be used without swapping."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return float("inf")


def free_gpu_gb():
    """Free GPU memory from nvidia-smi; None if there is no NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        return int(out.split()[0]) / 1024
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def ollama_gb():
    """RAM of all Ollama processes (the server and the loaded model), in GB."""
    ps = subprocess.run(["ps", "-eo", "pid,rss,args"], capture_output=True, text=True, check=True)
    lines = [line.split(None, 2) for line in ps.stdout.splitlines()[1:]]  # skip the header line
    return sum(int(rss) for _, rss, args in lines if "ollama" in args) / 1024**2


def memory_report():
    """Who uses RAM: free memory, this process, and Ollama."""
    own_kb = int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])
    return f"RAM free {free_ram_gb():.1f} GB, this run {own_kb / 1024**2:.1f} GB, ollama {ollama_gb():.1f} GB"


def row_for(path, label, result):
    """One saved line: the prediction, the label and the per-receipt scores."""
    s = score(result.receipt, label)
    return {
        "id": path.stem, "seconds": round(result.seconds, 2), "error": result.error,
        "f1": round(s["all"].f1(), 3), "exact": s["exact"],
        "wrong_fields": [f for f, c in s["fields"].items() if c.fp or c.fn],
        "items": [s["items"].tp, s["items"].fp, s["items"].fn],
        "predicted": result.receipt.model_dump(exclude_none=True),
        "label": label.model_dump(exclude_none=True),
    }  # fmt: skip


def evaluate(split, methods=METHODS):
    receipts = load_split(LAB / "data", split)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / f"{split}_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for method in methods:  # one method at a time, so each model loads once
        path = RESULTS / f"{split}_{method}.jsonl"
        done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
        todo = [(p, label) for p, label in receipts if p.stem not in done]
        print(f"{method}: {len(done)} done, {len(todo)} to go", flush=True)
        unload(MODEL)  # our own model from an earlier run or test: free it first
        time.sleep(3)  # give Ollama a moment to release the memory
        gpu = free_gpu_gb()
        if todo and gpu is not None and gpu < MIN_FREE_GPU_GB:
            sys.exit(
                f"Only {gpu:.1f} GB GPU memory free (need {MIN_FREE_GPU_GB}). Close GPU programs and rerun."
            )
        with path.open("a", encoding="utf-8") as out:
            for n, (image, label) in enumerate(todo, 1):
                if (ram := free_ram_gb()) < MIN_FREE_RAM_GB:
                    unload(MODEL)
                    sys.exit(f"Stopped safely: only {ram:.1f} GB RAM free. Close some programs and rerun: "
                             f"the {len(done) + n - 1} finished receipts are kept.")  # fmt: skip
                if ollama_gb() > MAX_OLLAMA_GB:
                    unload(MODEL)  # it reloads by itself on the next call
                    time.sleep(3)
                row = row_for(image, label, extract(image, method))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()  # on disk now, so nothing is lost if the run stops
                if n % 5 == 0:
                    print(f"  {method} {len(done) + n}/{len(receipts)}  {memory_report()}", flush=True)
        unload(MODEL)  # free the GPU for the next method
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        scores = [score(Receipt(**r["predicted"]), Receipt(**r["label"])) for r in rows]
        summary[method] = summarise(scores)
        summary[method]["seconds"] = sum(r["seconds"] for r in rows) / len(rows)
        summary[method]["errors"] = sum(r["error"] is not None for r in rows)
        summary_path.write_text(json.dumps(summary, indent=1))
        line = {k: round(v, 3) for k, v in summary[method].items() if isinstance(v, float)}
        print(method, json.dumps(line), flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2:] or METHODS)
