#!/usr/bin/env python3
"""
hx_elf_driver.py — Native Binary Pipe Driver for the Zero-GCC, Zero-Libc ELF64 `overcooked-hx` Engine

Streams 32-byte state frames over stdin/stdout pipes into the standalone static Linux x86-64 ELF64
executable synthesized directly from `overcooked-loop.hypercubical` via `#build-loop` (zero gcc, zero libc,
zero dynamic linker, bounded loop state in hardware registers / stack cells).

Frame ABI (little-endian):
  Input (32 bytes = `<4Q`):
    w0 : width (8b) | o0 (8b) | o1 (8b) | obs_flags (8b) | conflict_mask (16b)
    w1 : Chef 0 top-4 task costs packed as 4 x 15-bit unsigned ints
    w2 : Chef 1 top-4 task costs packed as 4 x 15-bit unsigned ints
    w3 : 3 ranked candidate next-cells for Chef 0 (bits 0..17) and Chef 1 (bits 18..35), 6 bits each

  Output (8 bytes = `<Q`):
    out0 : best_i (4b) | (best_j << 4) | (k0 << 8) | (k1 << 12) | (best_cost << 16)
           | (fiber_mask << 32) | (tick_count_24b << 40)
"""

from __future__ import annotations

import os
import struct
import subprocess
import time
from typing import Dict, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ELF_PATHS: Tuple[str, ...] = (
    os.path.join(HERE, "overcooked-hx"),
    os.path.join(HERE, "..", "hyperactivity", "build", "overcooked-hx"),
    os.path.join(os.path.expanduser("~"), "hyperactivity", "build", "overcooked-hx"),
    os.path.join(os.path.expanduser("~"), "avikj", "hyperactivity", "build", "overcooked-hx"),
)


def resolve_overcooked_elf(explicit_path: Optional[str] = None) -> str:
    candidates = ([explicit_path] if explicit_path else []) + list(DEFAULT_ELF_PATHS)
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "Standalone ELF64 `overcooked-hx` binary not found; build it via "
        "`./build/cubical experiments/overcooked/overcooked-loop.hypercubical`."
    )


def pack_costs_4x15(costs: Sequence[int]) -> int:
    padded = list(costs[:4]) + [9999] * max(0, 4 - len(costs))
    val = 0
    for idx, c in enumerate(padded):
        val |= (max(0, min(32767, int(c))) & 0x7FFF) << (15 * idx)
    return val


def pack_targets_3x6(p0_cells: Sequence[int], p1_cells: Sequence[int]) -> int:
    c0 = list(p0_cells[:3]) + [p0_cells[-1] if p0_cells else 0] * max(0, 3 - len(p0_cells))
    c1 = list(p1_cells[:3]) + [p1_cells[-1] if p1_cells else 0] * max(0, 3 - len(p1_cells))
    val = 0
    for idx, cell in enumerate(c0):
        val |= (int(cell) & 0x3F) << (6 * idx)
    for idx, cell in enumerate(c1):
        val |= (int(cell) & 0x3F) << (18 + 6 * idx)
    return val


def unpack_out64(out0: int) -> Dict[str, int]:
    return {
        "best_i": out0 & 0xF,
        "best_j": (out0 >> 4) & 0xF,
        "k0": (out0 >> 8) & 0xF,
        "k1": (out0 >> 12) & 0xF,
        "best_cost": (out0 >> 16) & 0xFFFF,
        "fiber": (out0 >> 32) & 0xFF,
        "ticks": (out0 >> 40) & 0xFFFFFF,
    }


class HXElfProcess:
    """Persistent zero-libc ELF64 `overcooked-hx` coprocess over OS pipes."""

    def __init__(self, elf_path: Optional[str] = None) -> None:
        self.elf_path = resolve_overcooked_elf(elf_path)
        with open(self.elf_path, "rb") as f:
            magic = f.read(4)
        if magic != b"\x7fELF":
            raise ValueError(f"{self.elf_path} is not an ELF binary (magic={magic!r})")
        self._proc = subprocess.Popen(
            [self.elf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

    def step_frame(
        self,
        width: int,
        o0: int,
        o1: int,
        obs_flags: int,
        conflict_mask: int,
        costs0: Sequence[int],
        costs1: Sequence[int],
        p0_cand_cells: Sequence[int],
        p1_cand_cells: Sequence[int],
    ) -> Dict[str, int]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        w0 = (
            (width & 0xFF)
            | ((o0 & 0xFF) << 8)
            | ((o1 & 0xFF) << 16)
            | ((obs_flags & 0xFF) << 24)
            | ((conflict_mask & 0xFFFF) << 32)
        )
        frame = struct.pack(
            "<4Q",
            w0,
            pack_costs_4x15(costs0),
            pack_costs_4x15(costs1),
            pack_targets_3x6(p0_cand_cells, p1_cand_cells),
        )
        self._proc.stdin.write(frame)
        reply = self._proc.stdout.read(8)
        if len(reply) != 8:
            raise RuntimeError(f"Short read from overcooked-hx ELF64 process ({len(reply)} bytes)")
        (out0,) = struct.unpack("<Q", reply)
        return unpack_out64(out0)

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)

    def __enter__(self) -> "HXElfProcess":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def self_test() -> Dict[str, float]:
    elf = resolve_overcooked_elf()
    size_bytes = os.path.getsize(elf)
    with HXElfProcess(elf) as proc:
        # 1. Verify vertex collision resolution + conflict-masked assignment + fiber refinement
        r1 = proc.step_frame(
            width=5,
            o0=6,
            o1=8,
            obs_flags=2,  # partner used counter -> fiber narrows from 15 (0b1111) to 14 (0b1110)
            conflict_mask=0b0001,  # (0,0) conflicts!
            costs0=[10, 20, 999, 999],
            costs1=[10, 12, 999, 999],
            p0_cand_cells=[7, 6, 6],
            p1_cand_cells=[7, 8, 8],  # (0,0) collides at cell 7 -> chooses (0,1) = (7,8)!
        )
        assert (r1["best_i"], r1["best_j"], r1["best_cost"]) == (0, 1, 22), r1
        assert (r1["k0"], r1["k1"]) == (0, 1), r1
        assert r1["fiber"] == 14 and r1["ticks"] == 1, r1

        # 2. Verify edge-swap collision resolution (6 -> 8 and 8 -> 6 swap rejected!)
        r2 = proc.step_frame(
            width=5,
            o0=6,
            o1=8,
            obs_flags=1,  # partner matched HX -> fiber narrows from 14 (0b1110) to 6 (0b0110)
            conflict_mask=0,
            costs0=[5, 15, 999, 999],
            costs1=[7, 19, 999, 999],
            p0_cand_cells=[8, 6, 6],
            p1_cand_cells=[6, 9, 8],  # (0,0) swaps 6<->8 -> chooses (0,1) = (8,9)!
        )
        assert (r2["best_i"], r2["best_j"], r2["best_cost"]) == (0, 0, 12), r2
        assert (r2["k0"], r2["k1"]) == (0, 1), r2
        assert r2["fiber"] == 6 and r2["ticks"] == 2, r2

    # 3. Throughput benchmark: 50,000 frames through raw Linux syscalls
    w0 = 5 | (6 << 8) | (8 << 16) | (2 << 24) | (0x0001 << 32)
    raw_frame = struct.pack(
        "<4Q",
        w0,
        pack_costs_4x15([10, 20, 999, 999]),
        pack_costs_4x15([10, 12, 999, 999]),
        pack_targets_3x6([7, 6, 6], [7, 8, 8]),
    )
    n_frames = 50000
    t0 = time.perf_counter()
    completed = subprocess.run([elf], input=raw_frame * n_frames, capture_output=True, check=True)
    dt_sec = time.perf_counter() - t0
    assert len(completed.stdout) == 8 * n_frames
    (last_word,) = struct.unpack("<Q", completed.stdout[-8:])
    assert unpack_out64(last_word)["ticks"] == n_frames
    return {
        "elf_bytes": size_bytes,
        "frames": n_frames,
        "elapsed_ms": round(dt_sec * 1000.0, 2),
        "ticks_per_sec": round(n_frames / dt_sec, 1),
        "us_per_tick": round((dt_sec * 1e6) / n_frames, 3),
    }


if __name__ == "__main__":
    stats = self_test()
    print(f"Verified standalone zero-libc ELF64 overcooked-hx: {stats}")
