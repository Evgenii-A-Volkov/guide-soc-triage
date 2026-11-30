"""Run the whole pipeline from the raw CSVs and log the time of every step.

Usage (from the repository root):
    python -m src.run_all            # everything, including the data build (about half an hour)
    python -m src.run_all --from clean

Output: results/pipeline_times.json (step, seconds, machine). Each step is the module's own command, so a step can
also be run alone (see README).
"""
import json
import os
import platform
import subprocess
import sys
import time

from src.config import RESULTS_DIR, ROOT

STEPS = [
    ("build_data", [sys.executable, "-m", "src.build_data"]),
    ("verify_data", [sys.executable, "-m", "src.verify_data"]),
    ("clean", [sys.executable, "-m", "src.clean"]),
    ("features", [sys.executable, "-m", "src.features"]),
    ("splits", [sys.executable, "-m", "src.splits"]),
    ("facts", [sys.executable, "-m", "src.facts"]),
    ("baselines", [sys.executable, "-m", "src.baselines"]),
    ("label_delay", [sys.executable, "-m", "src.label_delay"]),
    ("memory_official", [sys.executable, "-m", "src.memory_sets", "official"]),
    ("memory_delay0", [sys.executable, "-m", "src.memory_sets", "delay", "0"]),
    ("check_nested", [sys.executable, "-m", "src.check_nested"]),
    ("tests", [sys.executable, "-m", "pytest", "-q"]),
    ("eda_notebook", [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.timeout=3600", "notebooks/01_eda.ipynb"]),
]


def main():
    names = [s[0] for s in STEPS]
    first = names.index(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    import psutil
    log = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
                       "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "python": platform.python_version(),
                       "note": "the machine is shared with other long jobs; times are wall-clock under that load"},
           "first_step": STEPS[first][0], "steps": []}
    total = time.time()
    for name, cmd in STEPS[first:]:
        start = time.time()
        print(f"=== {name}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True,
                       stdout=subprocess.DEVNULL if name == "eda_notebook" else None)
        log["steps"].append({"step": name, "seconds": round(time.time() - start, 1)})
        print(f"=== {name} done in {time.time() - start:.0f} s", flush=True)
    log["total_seconds"] = round(time.time() - total, 1)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pipeline_times.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
