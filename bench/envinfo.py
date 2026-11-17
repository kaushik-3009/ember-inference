"""Capture the environment for every benchmark result (EVIDENCE.md requires it)."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=True, cwd=REPO
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def env_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git_sha": _run(["git", "rev-parse", "HEAD"]),
        "git_dirty": _run(["git", "status", "--porcelain", "--untracked-files=no"]) != "",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            compute_capability=f"{p.major}.{p.minor}",
            sm_count=p.multi_processor_count,
            vram_bytes=p.total_memory,
            driver=_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        )
    return info


class ClockSampler:
    """Samples GPU SM/memory clocks, power and throttle reasons while a measurement runs.

    Laptop GPUs change clocks with load (and drop them when the GPU idles waiting on the CPU),
    so every timing result records the clocks it ran at. Clocks are never locked by these
    scripts: that needs admin rights and would change the user's system settings.
    """

    QUERY = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active"

    def __init__(self, interval_ms: int = 200) -> None:
        self.interval_ms = interval_ms
        self._proc: subprocess.Popen[str] | None = None
        self.samples: list[dict[str, float | str]] = []

    def __enter__(self) -> ClockSampler:
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits",
                 f"-lms={self.interval_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )  # fmt: skip
        except OSError:
            self._proc = None
        return self

    def __exit__(self, *exc: object) -> None:
        if self._proc is None:
            return
        self._proc.terminate()
        out, _ = self._proc.communicate(timeout=5)
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            try:
                self.samples.append(
                    {"sm_mhz": float(parts[0]), "mem_mhz": float(parts[1]), "power_w": float(parts[2]),
                     "temp_c": float(parts[3]), "throttle": parts[4]}
                )  # fmt: skip
            except (ValueError, IndexError):
                continue

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"n_samples": 0}
        sm = sorted(float(s["sm_mhz"]) for s in self.samples)
        mem = sorted(float(s["mem_mhz"]) for s in self.samples)
        return {
            "n_samples": len(sm),
            "sm_mhz_min": sm[0],
            "sm_mhz_median": sm[len(sm) // 2],
            "sm_mhz_max": sm[-1],
            "mem_mhz_median": mem[len(mem) // 2],
            "frac_samples_idle_throttle": sum(
                1 for s in self.samples if int(str(s["throttle"]), 16) & 0x1
            )
            / len(self.samples),
        }


def write_result(name: str, payload: dict[str, Any]) -> Path:
    out_dir = REPO / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{name}_{stamp}.json"
    path.write_text(json.dumps({"env": env_info(), **payload}, indent=2) + "\n")
    return path
