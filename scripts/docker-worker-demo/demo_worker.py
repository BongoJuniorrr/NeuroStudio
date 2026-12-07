#!/usr/bin/env python3
"""Harmless demo worker simulating NeuroStudio worker isolation contracts."""
from __future__ import annotations

import argparse
import csv
import errno
import json
import math
import os
import socket
import tempfile
import time
from pathlib import Path

READONLY_ERRNOS = frozenset({errno.EROFS, errno.EACCES, errno.EPERM})
NET_ISOLATED_ERRNOS = frozenset({errno.ENETUNREACH, errno.EHOSTUNREACH})


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check_dataset_readonly(dataset_path: Path) -> tuple[bool, str]:
    """Return (True, detail) only if dataset_path exists and both dir and file are read-only."""
    dataset_dir = dataset_path.parent
    if not dataset_dir.is_dir():
        return False, f"Dataset directory does not exist: {dataset_dir}"
    if not dataset_path.is_file():
        return False, f"Dataset file does not exist: {dataset_path}"

    # 1. Verify creating a new file in dataset_dir fails with EROFS/EACCES/EPERM.
    probe = dataset_dir / f".write-probe-{os.getpid()}"
    try:
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        probe.unlink(missing_ok=True)
        return False, f"Directory {dataset_dir} is writable (probe file creation succeeded)"
    except OSError as exc:
        if exc.errno not in READONLY_ERRNOS:
            return False, f"Unexpected errno creating probe in {dataset_dir}: {exc.errno} ({exc.strerror})"

    # 2. Verify opening the existing dataset file for read-write fails with EROFS/EACCES/EPERM.
    try:
        with dataset_path.open("r+", encoding="utf-8"):
            pass
        return False, f"Existing dataset file {dataset_path} is writable (open r+ succeeded)"
    except OSError as exc:
        if exc.errno not in READONLY_ERRNOS:
            return False, f"Unexpected errno opening {dataset_path} r+: {exc.errno} ({exc.strerror})"

    return True, "Verified EROFS/EACCES/EPERM on both dataset directory and existing file"


def check_network_isolated() -> tuple[bool, str]:
    """Return (True, detail) only if namespace has no external interfaces/routes and TCP fails with ENETUNREACH/EHOSTUNREACH."""
    # 1. Inspect network interfaces via /sys/class/net (Linux).
    sys_net = Path("/sys/class/net")
    if sys_net.is_dir():
        ifaces = sorted(p.name for p in sys_net.iterdir())
        non_lo = [name for name in ifaces if name != "lo"]
        if non_lo:
            return False, f"Non-loopback network interfaces present: {non_lo}"
    else:
        return False, "/sys/class/net not available to verify network namespace"

    # 2. Inspect /proc/net/route for any non-loopback or default route.
    proc_route = Path("/proc/net/route")
    if not proc_route.is_file():
        return False, "/proc/net/route not available to verify routing table"
    route_lines = proc_route.read_text(encoding="utf-8").splitlines()
    for line in route_lines[1:]:
        parts = line.split()
        if not parts:
            continue
        iface = parts[0]
        if iface != "lo":
            return False, f"Non-loopback route found in /proc/net/route: {line.strip()}"

    # 3. Attempt outbound TCP connection; only ENETUNREACH/EHOSTUNREACH proves isolation.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        sock.connect(("1.1.1.1", 53))
        return False, "Outbound TCP connect to 1.1.1.1:53 succeeded"
    except OSError as exc:
        if exc.errno in NET_ISOLATED_ERRNOS:
            return True, f"Only loopback interface present and TCP connect blocked ({exc.strerror})"
        return False, f"TCP connect failed with non-isolation errno {exc.errno} ({exc.strerror})"
    finally:
        sock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuroStudio Docker worker isolation demo")
    parser.add_argument("directory", nargs="?", default="/workspace/run", help="Run directory")
    args = parser.parse_args()

    out = Path(args.directory)
    out.mkdir(parents=True, exist_ok=True)
    if os.getuid() == 0 or os.getgid() == 0:
        msg = "SECURITY_VIOLATION: Worker must not run as root (UID=0/GID=0)."
        print(msg, file=__import__("sys").stderr)
        try:
            atomic_json(out / "status.json", {"state": "FAILED", "error": msg})
        except OSError:
            pass
        return 1
    task = json.loads((out / "task.json").read_text(encoding="utf-8"))
    seq = 0

    def emit(kind: str, data: dict) -> None:
        nonlocal seq
        seq += 1
        event = {
            "seq": seq,
            "run_id": out.name,
            "type": kind,
            "time": time.time(),
            "data": data,
        }
        with (out / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()
        if kind == "status":
            atomic_json(out / "status.json", data)

    began = time.monotonic()
    timeout = float(task.get("timeout_seconds", 30))

    def control() -> None:
        if (out / "cancel").exists():
            raise InterruptedError("CANCELLED: Phát hiện file cờ cancel.")
        if time.monotonic() - began > timeout:
            raise TimeoutError("TIMEOUT: Đã vượt timeout_seconds.")

    try:
        emit("status", {"state": "PREPARING"})
        dataset_path = Path(task.get("dataset_path", "/workspace/dataset/sample.csv"))
        with dataset_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        values = [float(r["value"]) for r in rows]

        emit("status", {"state": "RUNNING"})
        epochs = int(task.get("epochs", 3))
        step_delay = float(task.get("step_delay_seconds", 0.2))
        for epoch in range(1, epochs + 1):
            control()
            time.sleep(step_delay)
            emit("metric", {"epoch": epoch, "rows": len(values), "mean": sum(values) / max(1, len(values))})

        control()
        uid = os.getuid()
        gid = os.getgid()
        dataset_ro, dataset_ro_detail = check_dataset_readonly(dataset_path)
        net_iso, net_iso_detail = check_network_isolated()
        row_count = len(values)
        mean_val = sum(values) / max(1, row_count)

        result = {
            "rows": row_count,
            "mean": mean_val,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "isolation": {
                "uid": uid,
                "gid": gid,
                "dataset_readonly": dataset_ro,
                "dataset_readonly_detail": dataset_ro_detail,
                "network_isolated": net_iso,
                "network_isolated_detail": net_iso_detail,
                "tmp_dir": tempfile.gettempdir(),
            },
        }
        atomic_json(out / "result.json", result)

        failures: list[str] = []
        if uid == 0:
            failures.append("uid == 0 (container must run as non-root)")
        if gid == 0:
            failures.append("gid == 0 (container must run with non-root gid)")
        if not dataset_ro:
            failures.append(f"dataset_readonly is False ({dataset_ro_detail})")
        if not net_iso:
            failures.append(f"network_isolated is False ({net_iso_detail})")
        if row_count != 3 or not math.isclose(mean_val, 15.0, rel_tol=1e-9):
            failures.append(f"unexpected sample calculation: rows={row_count}, mean={mean_val}")

        if failures:
            raise RuntimeError("Isolation/verification failed: " + "; ".join(failures))

        emit("status", {"state": "COMPLETED"})
        return 0
    except InterruptedError as exc:
        emit("status", {"state": "CANCELLED", "message": str(exc)})
        return 0
    except Exception as exc:
        (out / "error.log").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        emit("status", {"state": "FAILED", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
