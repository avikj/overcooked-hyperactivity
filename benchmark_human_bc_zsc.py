#!/usr/bin/env python3
"""
benchmark_human_bc_zsc.py — Empirical Zero-Shot Human-Proxy (`BC_test`) Evaluation on Berkeley 2019 Human Trials

Trains real PyTorch Behavioral Cloning (`BC_train` and held-out `BC_test` human proxy) on the UC Berkeley CHAI 2019
human-human gameplay dataset (`2019_hh_trials_train.pickle` & `2019_hh_trials_test.pickle`) across all 5 canonical
NeurIPS 2019 layouts in parallel, plus PyTorch Self-Play PPO (`PPO_SP`) and Human-Aware PPO (`PPO_BC`), and evaluates
zero-shot human-AI coordination (`AgentEvaluator`, both seats) with `HXOvercookedAgent` (0 priors, 0 scalar reward
fitting, 0 human training labels).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OVERCOOKED_AI_SRC = "/home/antigravity/overcooked_ai/src"
if OVERCOOKED_AI_SRC not in sys.path:
    sys.path.insert(0, OVERCOOKED_AI_SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from human_aware_rl.pytorch import (
    PyTorchBCAgent,
    PyTorchPPOAgent,
    train_bc_model,
    train_ppo_overcooked,
)
from overcooked_ai_py.agents.agent import AgentPair
from overcooked_ai_py.agents.benchmarking import AgentEvaluator

from hx_overcooked import HXKernel, HXOvercookedAgent

CANONICAL_LAYOUTS: List[str] = [
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit_o_1order",
]


def eval_pair_both_seats(
    ae: AgentEvaluator,
    agent_fn,
    bc_test_model,
    bc_test_meta: Dict[str, Any],
    games_per_seat: int = 3,
    seed_base: int = 1000,
) -> Dict[str, Any]:
    scores: List[float] = []
    seat0_scores: List[float] = []
    seat1_scores: List[float] = []

    for g in range(games_per_seat):
        np.random.seed(seed_base + g)
        a0 = agent_fn()
        h1 = PyTorchBCAgent(bc_test_model, bc_test_meta, stochastic=True)
        res0 = ae.evaluate_agent_pair(AgentPair(a0, h1), num_games=1, display=False)
        r0 = float(res0["ep_returns"][0])
        seat0_scores.append(r0)
        scores.append(r0)

        np.random.seed(seed_base + 500 + g)
        h0 = PyTorchBCAgent(bc_test_model, bc_test_meta, stochastic=True)
        a1 = agent_fn()
        res1 = ae.evaluate_agent_pair(AgentPair(h0, a1), num_games=1, display=False)
        r1 = float(res1["ep_returns"][0])
        seat1_scores.append(r1)
        scores.append(r1)

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "seat0_mean": round(float(np.mean(seat0_scores)), 2),
        "seat1_mean": round(float(np.mean(seat1_scores)), 2),
        "episodes": [float(x) for x in scores],
    }


def evaluate_single_layout(idx_and_layout: Tuple[int, str]) -> Tuple[str, Dict[str, Any]]:
    idx, layout = idx_and_layout
    torch.set_num_threads(1)
    t0 = time.time()
    HXKernel.get()

    bc_train_m, bc_train_meta = train_bc_model(
        layout_name=layout,
        dataset_type="train",
        max_samples=15000,
        epochs=45,
        batch_size=512,
        lr=3e-3,
        hidden_sizes=(64, 64),
        old_dynamics=True,
        seed=42 + idx,
    )
    bc_test_m, bc_test_meta = train_bc_model(
        layout_name=layout,
        dataset_type="test",
        max_samples=15000,
        epochs=45,
        batch_size=512,
        lr=3e-3,
        hidden_sizes=(64, 64),
        old_dynamics=True,
        seed=142 + idx,
    )

    ppo_sp_m, _ = train_ppo_overcooked(
        layout_name=layout,
        old_dynamics=True,
        horizon=400,
        partner=None,
        total_timesteps=24000,
        rollout_steps=1600,
        seed=242 + idx,
    )
    ppo_bc_m, _ = train_ppo_overcooked(
        layout_name=layout,
        old_dynamics=True,
        horizon=400,
        partner=PyTorchBCAgent(bc_train_m, bc_train_meta, stochastic=True),
        total_timesteps=24000,
        rollout_steps=1600,
        seed=342 + idx,
    )

    ae = AgentEvaluator.from_layout_name(
        mdp_params={"layout_name": layout, "old_dynamics": True},
        env_params={"horizon": 400},
    )

    np.random.seed(900 + idx)
    sp_self = ae.evaluate_agent_pair(
        AgentPair(
            PyTorchPPOAgent(ppo_sp_m, stochastic=True),
            PyTorchPPOAgent(ppo_sp_m, stochastic=True),
        ),
        num_games=3,
        display=False,
    )
    ppo_sp_self_mean = round(float(np.mean(sp_self["ep_returns"])), 2)

    bc_pair_res = eval_pair_both_seats(
        ae,
        lambda: PyTorchBCAgent(bc_train_m, bc_train_meta, stochastic=True),
        bc_test_m,
        bc_test_meta,
        games_per_seat=3,
        seed_base=1000 + 100 * idx,
    )
    ppo_sp_zsc_res = eval_pair_both_seats(
        ae,
        lambda: PyTorchPPOAgent(ppo_sp_m, stochastic=True),
        bc_test_m,
        bc_test_meta,
        games_per_seat=3,
        seed_base=1000 + 100 * idx,
    )
    ppo_bc_zsc_res = eval_pair_both_seats(
        ae,
        lambda: PyTorchPPOAgent(ppo_bc_m, stochastic=True),
        bc_test_m,
        bc_test_meta,
        games_per_seat=3,
        seed_base=1000 + 100 * idx,
    )
    hx_zsc_res = eval_pair_both_seats(
        ae,
        lambda: HXOvercookedAgent(),
        bc_test_m,
        bc_test_meta,
        games_per_seat=3,
        seed_base=1000 + 100 * idx,
    )

    dt = round(time.time() - t0, 1)
    payload = {
        "elapsed_sec": dt,
        "bc_train_samples": bc_train_meta["num_samples"],
        "bc_train_val_acc": bc_train_meta["val_accuracy"],
        "bc_test_samples": bc_test_meta["num_samples"],
        "bc_test_val_acc": bc_test_meta["val_accuracy"],
        "ppo_sp_self_play": ppo_sp_self_mean,
        "bc_train_plus_bc_test": bc_pair_res,
        "ppo_sp_plus_bc_test": ppo_sp_zsc_res,
        "ppo_bc_plus_bc_test": ppo_bc_zsc_res,
        "hx_plus_bc_test": hx_zsc_res,
        "hx_live_kernel_calls": HXKernel.get().live_calls,
    }
    return layout, payload


def main() -> None:
    t_start = time.time()
    # Pre-build MotionPlanners once in main process so worker processes never race on pickle creation
    for layout in CANONICAL_LAYOUTS:
        AgentEvaluator.from_layout_name(
            mdp_params={"layout_name": layout, "old_dynamics": True},
            env_params={"horizon": 400},
        )

    results: Dict[str, Any] = {
        "benchmark": "NeurIPS 2019 Overcooked-AI Zero-Shot Coordination with Held-Out Neural Human Proxy (BC_test)",
        "dataset": "UC Berkeley CHAI 2019_hh_trials_train.pickle + 2019_hh_trials_test.pickle",
        "horizon": 400,
        "old_dynamics": True,
        "games_per_pairing": 6,
        "layouts": {},
    }

    with ProcessPoolExecutor(max_workers=5) as pool:
        futs = {
            pool.submit(evaluate_single_layout, (idx, layout)): layout
            for idx, layout in enumerate(CANONICAL_LAYOUTS)
        }
        for fut in as_completed(futs):
            layout, payload = fut.result()
            results["layouts"][layout] = payload
            print(
                f"[{payload['elapsed_sec']}s] {layout}: "
                f"BC+BC_test={payload['bc_train_plus_bc_test']['mean']} | "
                f"PPO_SP+BC_test={payload['ppo_sp_plus_bc_test']['mean']} | "
                f"PPO_BC+BC_test={payload['ppo_bc_plus_bc_test']['mean']} | "
                f"HX+BC_test={payload['hx_plus_bc_test']['mean']}!",
                flush=True,
            )

    ordered = {lay: results["layouts"][lay] for lay in CANONICAL_LAYOUTS}
    results["layouts"] = ordered
    results["summary_means"] = {
        k: round(
            float(np.mean([ordered[lay][k]["mean"] for lay in CANONICAL_LAYOUTS])),
            2,
        )
        for k in (
            "bc_train_plus_bc_test",
            "ppo_sp_plus_bc_test",
            "ppo_bc_plus_bc_test",
            "hx_plus_bc_test",
        )
    }
    results["total_hx_live_kernel_calls"] = int(
        sum(ordered[lay]["hx_live_kernel_calls"] for lay in CANONICAL_LAYOUTS)
    )
    results["elapsed_sec"] = round(time.time() - t_start, 1)

    out_path = os.path.join(HERE, "results_human_bc_zsc.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved 5-layout empirical human-BC ZSC results to {out_path}:", flush=True)
    print(json.dumps(results["summary_means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
