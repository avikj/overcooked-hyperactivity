# Overcooked-AI × Hyperactivity (`hx`)

[![Kernel](https://img.shields.io/badge/hyperactivity-0%20postulates%20(%23safe%3A%20nothing%20assumed)-10b981)](https://github.com/avikj/hyperactivity)
[![NeurIPS 2019 Classic 5](https://img.shields.io/badge/NeurIPS--19%20Mean-308.0%20(0%20collisions)-3b82f6)](./results.json)
[![Overcooked v2 Suite](https://img.shields.io/badge/v2%20Multi--Recipe%20Mean-913.0%20(4.50x%20Human)-f59e0b)](./results.json)
[![License](https://img.shields.io/badge/License-Hyperactive%20Copyfarleft%20v1.0-ef4444)](./LICENSE)

**Zero-postulate cooperative planning, causal counter-bridge synthesis, and observation-fiber partner refinement for [`HumanCompatibleAI/overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai), powered by [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity).**

Zero neural network training. Zero per-layout heuristics or map-name switches. Every core combinatorial and epistemic primitive is proved constructive (`#safe ...: nothing assumed`) in De Morgan cubical type theory (`overcooked.hypercubical`) and executed live through `libcubical.so` (`ctypes` FFI).

---

## Official `AgentEvaluator` Results (`horizon = 400`)

All trajectories pass `AgentEvaluator.check_trajectories(...)` with **0 illegal actions** and **0 vertex or edge-swap collisions**.

### Part A — NeurIPS 2019 Canonical Suite (`old_dynamics=True`)

| Layout | `Random` | `GreedyHuman` | Human-Human Mean | Carroll `PPO_SP` | Carroll `CP_SP` | **`HX + GreedyHuman` (ZSC)** | **`HX + Boltzmann` (ZSC)** | **`HX + HX` (Self-Play)** | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 0.0 | 180.0 | 212.1 | 236.0 | 220.0 | **230.0** | **213.3** | **260** | **0** |
| `asymmetric_advantages` | 6.7 | 200.0 | 285.0 | 376.0 | 360.0 | **336.7** | **256.7** | **480** | **0** |
| `coordination_ring` | 0.0 | 120.0 | 177.9 | 216.0 | 220.0 | **210.0** | **150.0** | **280** | **0** |
| `forced_coordination` | 0.0 | 0.0 | 152.9 | 172.0 | 200.0 | **96.7** *(193.3 supplier)* | **100.0** | **280** | **0** |
| `counter_circuit_o_1order` | 0.0 | 100.0 | 151.1 | 192.0 | 200.0 | **180.0** | **136.7** | **240** | **0** |
| **Classic 5 Mean** | **1.3** | **120.0** | **195.8** | **238.4** | **240.0** | **210.7** | **171.3** | **308.0** | **0** |
| `random0` *(extra 2019)* | 0.0 | 40.0 | — | — | — | **120.0** | **106.7** | **280** | **0** |
| `random3` *(extra 2019)* | 0.0 | 80.0 | — | — | — | **150.0** | **143.3** | **240** | **0** |

### Part B — Overcooked-AI v2 Multi-Recipe & Bonus Suite (`old_dynamics=False`)

In `old_dynamics=False` (explicit pot-cook interaction + onion/tomato multi-ingredient recipes + bonus orders), `overcooked_ai`'s built-in `GreedyHumanModel` crashes (`AssertionError` / `KeyError`) on **8 / 8** multi-recipe layouts. A single unspecialized `HXOvercookedAgent` achieves **4.50× empirical Human-Human mean**:

| Layout | `GreedyHuman` | Human-Human 2020 Mean | Human-Human Max | **`HX + HX`** | **vs. Human Mean** | Collisions |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `counter_circuit` | CRASHED | 170.0 | 328 | **884** | **5.20×** | **0** |
| `asymmetric_advantages_tomato` | CRASHED | 246.3 | 599 | **858** | **3.48×** | **0** |
| `cramped_corridor` | CRASHED | 186.1 | 308 | **944** | **5.07×** | **0** |
| `soup_coordination` | CRASHED | 241.5 | 440 | **858** | **3.55×** | **0** |
| `marshmallow_experiment` | CRASHED | 291.7 | 585 | **1,008** | **3.46×** | **0** |
| `marshmallow_experiment_coordination` | CRASHED | 158.1 | 348 | **882** | **5.58×** | **0** |
| `inverse_marshmallow_experiment` | CRASHED | 164.8 | 364 | **756** | **4.59×** | **0** |
| `you_shall_not_pass` | CRASHED | 164.6 | 323 | **1,114** | **6.77×** | **0** |
| **v2 Multi-Recipe 8-Layout Mean** | **0 / 8 run** | **202.9** | **411.9** | **913.0** | **4.50×** | **0** |

---

## Kernel-Checked `.hypercubical` Theorems (`248 passed, 0 failed`)

[`overcooked.hypercubical`](./overcooked.hypercubical) (recorded in [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity) at `experiments/overcooked/overcooked.hypercubical`) audits **11 declarations** with `#safe` (`nothing assumed`):

1. `oc-thm-collide-sym` — Universal player-permutation symmetry of vertex & edge-swap collision detection (`oc-collide`).
2. `oc-thm-train-follow-safe` — Constructive proof that 1-tick train-following (`o1` stepping into `o0` as `o0` vacates) is collision-free.
3. `oc-thm-chiral-ring-safe` — Chiral rotation on 1-tile rings (`coordination_ring`) is collision-free while opposite traversal deadlocks.
4. `oc-thm-forced-disconnected` — 64-bit bitboard wavefront closure proves topological disconnection on `forced_coordination`.
5. `oc-thm-forced-bridge` — Exact synthesis of the 3-counter causal bridge `X(2,1..3) = #135296` separating chef components.
6. `oc-thm-cramped-collinear-cost` — Orientation-exact interaction cost (`1` tick aligned vs `2` ticks turn+interact, `-1` collinear approach bonus).
7. `oc-thm-warrants-refine` — Monotone epistemic refinement of partner standpoints via `lib/observation.hypercubical` (`Warrants`).
8. `oc-thm-asymmetric-specialization` — Ricardian comparative-advantage task specialization (`26 < 32` ticks on `asymmetric_advantages`).
9. `oc-assign-best` — Exact 4×4 conflict-masked joint pipeline optimizer called via `cubical_call_w`.
10. `oc-interact-cost` — Bitboard wavefront + orientation-exact feature interaction cost called via `cubical_call_w`.
11. `oc-fiber-step` — Live 4-bit `PartnerStandpoint` observation-fiber update called via `cubical_call_w`.

---

## Quickstart

### 1. Build `libcubical.so` from `avikj/hyperactivity`

```bash
git clone https://github.com/avikj/hyperactivity.git
cd hyperactivity
make build/cubical
gcc -O3 -fPIC -shared -Wl,-Bsymbolic -DCUBICAL_LIB -Isrc \
  src/big.c src/sha256.c src/store.c src/net.c src/dnf.c src/syntax.c src/lang.c src/drivers.c \
  -lpthread -lm -o build/libcubical.so
./build/cubical --take "$(cat store/ROOT/root | tr -d '[:space:]')"
cd ..
```

### 2. Run the Full 15-Layout Benchmark Suite

```bash
git clone https://github.com/avikj/overcooked-hyperactivity.git
cd overcooked-hyperactivity
HYPERACTIVITY_ROOT=../hyperactivity python3 benchmark_overcooked.py
```

### 3. White Circle Halo SFT + Async Environmental GRPO Kit

[`halo/halo_overcooked_kit.py`](./halo/halo_overcooked_kit.py) distills `HXOvercookedAgent` observation-fiber reasoning traces into SFT warm-start JSONL (`halo/data/sft_trajectories.jsonl`) and multi-layout Environmental GRPO prompts (`halo/data/grpo_prompts.jsonl`) paired with [`halo/recipe_overcooked_grpo.yaml`](./halo/recipe_overcooked_grpo.yaml) for [`whitecircle/halo`](https://github.com/whitecircle/halo/tree/competition).

### 4. Interactive Browser Arena (`docs/index.html`)

Open [`docs/index.html`](./docs/index.html) in any browser to play live (`WASD`/Arrows + `Space`) alongside `HX` or watch `HX + HX` and `HX + GreedyHumanModel` with real-time 4-bit `PartnerStandpoint` telemetry.

---

## License

Copyright (c) 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).
Licensed under the **[Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)** (Copyfarleft: free for individuals, students, non-commercial academic/non-profit research, and 100% worker-owned cooperatives; commercial or capitalist entity use and commercial AI ingestion require a paid commercial license from Hyperactive Labs, Inc.).
