"""Run the hardware-fault line in priority order inside ONE GPU job (report/tmlr_plan.md, section 6).

    python gpu_run.py --name hw_all -- .venv/Scripts/python.exe hw_run.py

Stages: precisions and range restriction (E4), scoring of the silent instances, bit and layer attribution
(A7), transient faults (S1). Every stage skips what is already on disk, and a stage that fails is
reported and does not stop the later ones, so the command can simply be started again.
"""
from __future__ import annotations

import sys
import time
import traceback

import hw_census
import hw_eval
import hw_transient

STAGES = [
    ("census: precisions and range restriction", hw_census.main, ["--parts", "fp32", "fp16", "int8"]),
    ("score silent instances", hw_eval.main, []),
    ("census: attribution", hw_census.main, ["--parts", "attrib"]),
    ("collect again (adds attribution)", hw_eval.main, []),
    ("transient faults", hw_transient.main, []),
]


def main():
    extra = sys.argv[1:]                       # for example: --seeds 0
    failed = []
    for name, fn, args in STAGES:
        t0 = time.time()
        print(f"=== {name}", flush=True)
        sys.argv = [name] + args + extra
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failed.append(name)
        print(f"=== {name}: {time.time() - t0:.0f}s", flush=True)
    print("failed stages:", failed if failed else "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
