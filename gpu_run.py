"""Run GPU commands strictly one at a time on this machine.

    python gpu_run.py --name strong_s0 -- .venv/Scripts/python.exe strong_train.py --seed 0

Every command that imports torch must be started through this wrapper (by any session or agent).
The wrapper itself is a tiny process: it waits until
  * the lock file results/.gpu_lock is free (it holds the process id of the owner; a lock whose owner
    is no longer running is taken over), and
  * the system's committed memory is below 60% of the commit limit,
then runs the command, and releases the lock when the command ends. Start, end, exit code and the
committed-memory level are appended to results/gpu_queue.log.

Background: on 2026-12-06 about eight GPU processes at once exhausted system memory and the machine
blue-screened inside the graphics driver.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parent / "results" / ".gpu_lock"
LOG = Path(__file__).resolve().parent / "results" / "gpu_queue.log"
TICKETS = Path(__file__).resolve().parent / "results" / ".gpu_queue"
MAX_COMMIT = 0.60


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_fraction() -> float:
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return 1.0 - m.ullAvailPageFile / m.ullTotalPageFile


def alive(pid: int) -> bool:
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wt.HANDLE
    h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = wt.DWORD()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259            # STILL_ACTIVE


def log(text: str):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")


def acquire(name: str):
    """First come, first served: every waiter holds a ticket named by its arrival time; only the oldest
    live ticket may take the lock. A newcomer also yields for 20 s first, so that a chain of commands
    cannot re-take the lock in the instant it is released while others have been waiting."""
    TICKETS.mkdir(parents=True, exist_ok=True)
    ticket = TICKETS / f"{time.time_ns()}_{os.getpid()}"
    ticket.write_text(name, encoding="utf-8")
    time.sleep(20)
    try:
        while True:
            oldest = None
            for t in sorted(TICKETS.iterdir(), key=lambda q: q.name):
                try:
                    if alive(int(t.name.split("_")[1])):
                        oldest = t
                        break
                    t.unlink(missing_ok=True)
                except (ValueError, IndexError, OSError):
                    continue
            if oldest is not None and oldest.name == ticket.name:
                try:
                    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, f"{os.getpid()} {name}".encode())
                    os.close(fd)
                    return
                except FileExistsError:
                    try:
                        owner = int(LOCK.read_text().split()[0])
                        if not alive(owner):
                            LOCK.unlink(missing_ok=True)
                            continue
                    except (ValueError, IndexError, OSError):
                        pass
            time.sleep(5)
    finally:
        ticket.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("no command given")
    # Windows cannot start "./relative/forward/slash.exe" directly: make the program path absolute
    for cand in (Path(cmd[0]), Path(cmd[0] + ".exe")):
        if cand.exists():
            cmd[0] = str(cand.resolve())
            break
    code = 1
    t_wait = time.time()
    acquire(args.name)
    try:
        while commit_fraction() > MAX_COMMIT:
            log(f"{args.name}: committed memory {commit_fraction():.0%} is above {MAX_COMMIT:.0%}, waiting")
            time.sleep(30)
        log(f"{args.name}: start after waiting {time.time() - t_wait:.0f}s, committed memory {commit_fraction():.0%} | {' '.join(cmd)}")
        t0 = time.time()
        code = subprocess.call(cmd)
        log(f"{args.name}: end, exit code {code}, {time.time() - t0:.0f}s, committed memory {commit_fraction():.0%}")
    finally:
        LOCK.unlink(missing_ok=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
