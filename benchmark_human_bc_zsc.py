#!/usr/bin/env python3
"""
benchmark_human_bc_zsc.py — Head-to-Head Zero-Shot Coordination Against Official UC Berkeley CHAI Checkpoints

Evaluates `HXOvercookedAgent` (0 priors, 0 scalar reward fitting, 0 human training labels) directly
against UC Berkeley CHAI's official pre-trained BAIR models (`Rllib*SP` self-play PPO at 13.2M-15.6M
steps, `Rllib*BC` human-aware PPO at 13.2M-15.6M steps, and official TF2 `bc_params` `BC_train`)
across all 5 canonical NeurIPS 2019 layouts (`N = 20` episodes per layout = 10 Seat 0 + 10 Seat 1 =
100 episodes per method):

  1. Held-Out Neural Human Proxy (`H_proxy = BC_test`, trained on 100% of held-out
     `2019_hh_trials_test.pickle` following CHAI's `behavior_cloning_tf2.py` protocol).
  2. Direct Cross-Play with CHAI's Official `BC_train` (`bc_params`, the exact partner
     network against which `Rllib*BC` was trained for 13.2M-15.6M steps).
  3. Self-Play sanity check confirming CHAI's official `Rllib*SP` checkpoints reproduce
     published NeurIPS 2019 self-play performance (`~246` 5-layout mean).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _discover_overcooked_src() -> str:
    env_repo = os.environ.get("OVERCOOKED_REPO")
    if env_repo and os.path.isdir(os.path.join(env_repo, "src", "human_aware_rl", "pytorch")):
        return os.path.abspath(os.path.join(env_repo, "src"))
    home = os.path.expanduser("~")
    for cand in (
        os.path.join(HERE, "..", "overcooked_ai", "src"),
        os.path.join(home, "overcooked_ai", "src"),
    ):
        if os.path.isdir(os.path.join(cand, "human_aware_rl", "pytorch")):
            return os.path.abspath(cand)
    return ""


_OC_SRC = _discover_overcooked_src()
if _OC_SRC and _OC_SRC not in sys.path:
    sys.path.insert(0, _OC_SRC)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from human_aware_rl.pytorch import (
    PyTorchBCAgent,
    load_official_bc_agent,
    load_official_rllib_agent,
    train_bc_model,
)
from overcooked_ai_py.agents.agent import Agent, AgentPair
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
    agent_fn: Callable[[], Agent],
    partner_fn: Callable[[], Agent],
    games_per_seat: int = 10,
    seed_base: int = 1000,
) -> Dict[str, Any]:
    scores: List[float] = []
    seat0_scores: List[float] = []
    seat1_scores: List[float] = []

    for g in range(games_per_seat):
        np.random.seed(seed_base + g)
        res0 = ae.evaluate_agent_pair(
            AgentPair(agent_fn(), partner_fn()), num_games=1, display=False, info=False
        )
        r0 = float(res0["ep_returns"][0])
        seat0_scores.append(r0)
        scores.append(r0)

        np.random.seed(seed_base + 500 + g)
        res1 = ae.evaluate_agent_pair(
            AgentPair(partner_fn(), agent_fn()), num_games=1, display=False, info=False
        )
        r1 = float(res1["ep_returns"][0])
        seat1_scores.append(r1)
        scores.append(r1)

    arr = np.asarray(scores, dtype=np.float64)
    se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=1)), 2),
        "se": round(se, 2),
        "seat0_mean": round(float(np.mean(seat0_scores)), 2),
        "seat1_mean": round(float(np.mean(seat1_scores)), 2),
        "n_episodes": len(scores),
        "episodes": [float(x) for x in scores],
    }


def evaluate_single_layout(idx_and_layout: Tuple[int, str]) -> Tuple[str, Dict[str, Any]]:
    idx, layout = idx_and_layout
    torch.set_num_threads(1)
    t0 = time.time()
    HXKernel.get()

    # 1. Train held-out H_proxy (BC_test) on 100% of 2019_hh_trials_test.pickle using CHAI's exact protocol
    bc_test_m, bc_test_meta = train_bc_model(
        layout_name=layout,
        dataset_type="test",
        epochs=100,
        batch_size=64,
        lr=1e-3,
        normalize_obs=False,
        old_dynamics=True,
        seed=100 + idx,
    )

    # 2. Load CHAI's official pre-trained BAIR models once per layout (13.2M-15.6M timesteps)
    import copy

    ae = AgentEvaluator.from_layout_name(
        mdp_params={"layout_name": layout, "old_dynamics": True},
        env_params={"horizon": 400},
    )
    off_sp = load_official_rllib_agent(layout, mode="sp", stochastic=True)
    off_pbc = load_official_rllib_agent(layout, mode="bc", stochastic=True)
    off_bc = load_official_bc_agent(layout, stochastic=True)
    off_sp.set_mdp(ae.env.mdp)
    off_pbc.set_mdp(ae.env.mdp)
    off_bc.set_mdp(ae.env.mdp)
    shared_mlam = getattr(off_bc, "_mlam", None)

    def _clone_agent(base_ag: Agent) -> Agent:
        ag = copy.copy(base_ag)
        ag.reset()
        return ag

    # Sanity check: official BAIR PPO_SP self-play
    np.random.seed(900 + idx)
    sp_self = ae.evaluate_agent_pair(
        AgentPair(_clone_agent(off_sp), _clone_agent(off_sp)),
        num_games=5,
        display=False,
        info=False,
    )
    off_sp_self_mean = round(float(np.mean(sp_self["ep_returns"])), 2)

    h_proxy_fn = lambda: PyTorchBCAgent(bc_test_m, bc_test_meta, mlam=shared_mlam, stochastic=True)
    off_bc_fn = lambda: _clone_agent(off_bc)
    off_sp_fn = lambda: _clone_agent(off_sp)
    off_pbc_fn = lambda: _clone_agent(off_pbc)
    hx_fn = lambda: HXOvercookedAgent()

    # Panel A: Held-Out Neural Human Proxy (H_proxy = BC_test) across both seats (N=20)
    zsc_bc = eval_pair_both_seats(ae, off_bc_fn, h_proxy_fn, games_per_seat=10, seed_base=1000 + 100 * idx)
    zsc_sp = eval_pair_both_seats(ae, off_sp_fn, h_proxy_fn, games_per_seat=10, seed_base=1000 + 100 * idx)
    zsc_pbc = eval_pair_both_seats(ae, off_pbc_fn, h_proxy_fn, games_per_seat=10, seed_base=1000 + 100 * idx)
    zsc_hx = eval_pair_both_seats(ae, hx_fn, h_proxy_fn, games_per_seat=10, seed_base=1000 + 100 * idx)

    # Panel B: Direct Cross-Play with CHAI Official BC_train across both seats (N=10)
    # Note: off_pbc was explicitly trained for 13.2M-15.6M steps against this exact off_bc network (in-distribution),
    # whereas HX is 100% zero-shot (0 human data, 0 priors).
    xplay_bc = eval_pair_both_seats(ae, off_bc_fn, off_bc_fn, games_per_seat=5, seed_base=3000 + 100 * idx)
    xplay_sp = eval_pair_both_seats(ae, off_sp_fn, off_bc_fn, games_per_seat=5, seed_base=3000 + 100 * idx)
    xplay_pbc = eval_pair_both_seats(ae, off_pbc_fn, off_bc_fn, games_per_seat=5, seed_base=3000 + 100 * idx)
    xplay_hx = eval_pair_both_seats(ae, hx_fn, off_bc_fn, games_per_seat=5, seed_base=3000 + 100 * idx)

    dt = round(time.time() - t0, 1)
    payload = {
        "elapsed_sec": dt,
        "official_ppo_sp_timesteps": off_sp.global_timestep,
        "official_ppo_bc_timesteps": off_pbc.global_timestep,
        "official_ppo_sp_self_play": off_sp_self_mean,
        "bc_test_samples": bc_test_meta["num_samples"],
        "bc_test_val_acc": bc_test_meta["val_accuracy"],
        "held_out_h_proxy": {
            "official_bc_train": zsc_bc,
            "official_ppo_sp": zsc_sp,
            "official_ppo_bc": zsc_pbc,
            "hx_zero_prior": zsc_hx,
        },
        "official_bc_train_partner": {
            "official_bc_train": xplay_bc,
            "official_ppo_sp": xplay_sp,
            "official_ppo_bc_in_dist": xplay_pbc,
            "hx_zero_shot": xplay_hx,
        },
        "hx_live_kernel_calls": HXKernel.get().live_calls,
    }
    return layout, payload


def main() -> None:
    t_start = time.time()
    for layout in CANONICAL_LAYOUTS:
        AgentEvaluator.from_layout_name(
            mdp_params={"layout_name": layout, "old_dynamics": True},
            env_params={"horizon": 400},
        )

    results: Dict[str, Any] = {
        "benchmark": "NeurIPS 2019 Overcooked-AI Zero-Shot Coordination Against Official UC Berkeley CHAI Pre-Trained Models",
        "official_checkpoints": "HumanCompatibleAI/overcooked_ai Rllib*SP (13.2M-15.6M steps), Rllib*BC (13.2M-15.6M steps), and TF2 bc_params",
        "held_out_dataset": "UC Berkeley CHAI 2019_hh_trials_test.pickle (100% of test trials per layout)",
        "horizon": 400,
        "old_dynamics": True,
        "episodes_per_layout_h_proxy": 20,
        "episodes_per_layout_official_bc": 10,
        "layouts": {},
    }

    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(evaluate_single_layout, (idx, layout)): layout
            for idx, layout in enumerate(CANONICAL_LAYOUTS)
        }
        for fut in as_completed(futs):
            layout, payload = fut.result()
            results["layouts"][layout] = payload
            hp = payload["held_out_h_proxy"]
            xp = payload["official_bc_train_partner"]
            print(
                f"[{payload['elapsed_sec']}s] {layout} (SP_self={payload['official_ppo_sp_self_play']}):\n"
                f"  H_proxy (N=20): OffBC={hp['official_bc_train']['mean']}±{hp['official_bc_train']['se']} | "
                f"OffPPO_SP={hp['official_ppo_sp']['mean']}±{hp['official_ppo_sp']['se']} | "
                f"OffPPO_BC={hp['official_ppo_bc']['mean']}±{hp['official_ppo_bc']['se']} | "
                f"HX={hp['hx_zero_prior']['mean']}±{hp['hx_zero_prior']['se']}\n"
                f"  OffBC   (N=10): OffBC={xp['official_bc_train']['mean']}±{xp['official_bc_train']['se']} | "
                f"OffPPO_SP={xp['official_ppo_sp']['mean']}±{xp['official_ppo_sp']['se']} | "
                f"OffPPO_BC(in-dist)={xp['official_ppo_bc_in_dist']['mean']}±{xp['official_ppo_bc_in_dist']['se']} | "
                f"HX(0-shot)={xp['hx_zero_shot']['mean']}±{xp['hx_zero_shot']['se']}",
                flush=True,
            )

    ordered = {lay: results["layouts"][lay] for lay in CANONICAL_LAYOUTS}
    results["layouts"] = ordered
    results["summary_5_layout_means"] = {
        "official_ppo_sp_self_play": round(
            float(np.mean([ordered[lay]["official_ppo_sp_self_play"] for lay in CANONICAL_LAYOUTS])), 2
        ),
        "held_out_h_proxy": {
            k: round(
                float(np.mean([ordered[lay]["held_out_h_proxy"][k]["mean"] for lay in CANONICAL_LAYOUTS])),
                2,
            )
            for k in ("official_bc_train", "official_ppo_sp", "official_ppo_bc", "hx_zero_prior")
        },
        "official_bc_train_partner": {
            k: round(
                float(np.mean([ordered[lay]["official_bc_train_partner"][k]["mean"] for lay in CANONICAL_LAYOUTS])),
                2,
            )
            for k in ("official_bc_train", "official_ppo_sp", "official_ppo_bc_in_dist", "hx_zero_shot")
        },
    }
    results["total_wall_sec"] = round(time.time() - t_start, 1)

    out_path = os.path.join(HERE, "results_human_bc_zsc.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== 5-LAYOUT SUMMARY MEANS ===")
    print(json.dumps(results["summary_5_layout_means"], indent=2))


if __name__ == "__main__":
    main()
