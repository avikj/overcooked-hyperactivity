# Overcooked-AI × Hyperactivity (`hx`)

[![Kernel](https://img.shields.io/badge/hyperactivity-0%20postulates%20(%23safe%3A%20nothing%20assumed)-000000)](https://github.com/avikj/hyperactivity)
[![ELF64](https://img.shields.io/badge/%23build--loop-zero--libc%20ELF64%20(6%2C368%20ticks%2Fs)-ff0a94)](./overcooked-loop.hypercubical)
[![Held-Out H_proxy ZSC](https://img.shields.io/badge/Held--Out%20H__proxy%20ZSC-119.8%20(%2B42.3%25%20vs%20Official%20PPO__BC%2084.2)-ff0a94)](./results_human_bc_zsc.json)
[![NeurIPS 2019 Classic 5](https://img.shields.io/badge/NeurIPS--19%20Mean-308.0%20(0%20collisions)-000000)](./results.json)
[![Overcooked v2 Suite](https://img.shields.io/badge/v2%20Multi--Recipe%20Mean-913.0%20(4.50x%20Human)-000000)](./results.json)
[![License](https://img.shields.io/badge/License-Hyperactive%20Copyfarleft%20v1.0-ff0a94)](./LICENSE)

Zero-postulate cooperative planning, standalone zero-libc ELF64 hardware synthesis (`#build-loop`), and observation-fiber partner refinement for [`HumanCompatibleAI/overcooked_ai`](https://github.com/HumanCompatibleAI/overcooked_ai), built on [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity).

- **Live interactive arena (`WASD` / Arrows + `Space`)**: <https://avikj.github.io/overcooked-hyperactivity/>
- **Zero priors, zero human training labels, zero map-name hardcoding**: every combinatorial and epistemic primitive is proved constructive in De Morgan cubical type theory ([`overcooked.hypercubical`](./overcooked.hypercubical) & [`overcooked-loop.hypercubical`](./overcooked-loop.hypercubical)), checked by conversion across **`1,336,236,506` interaction steps** (`#safe`: nothing assumed), and compiled directly to both `libcubical.so` (`ctypes` FFI) and a standalone **`995,872`-byte zero-gcc, zero-libc Linux x86-64 ELF64 executable (`overcooked-hx`)**.

---

## 1. Zero-Shot Coordination Against Official UC Berkeley CHAI Pre-Trained Models

All RL and imitation baselines below are **UC Berkeley CHAI's own official pre-trained BAIR checkpoints** shipped in `overcooked_ai` (`Rllib*SP` self-play PPO trained for `13.2M–15.6M` environment steps, `Rllib*BC` human-aware PPO trained for `13.2M–15.6M` steps against `BC_train`, and official TF2 `bc_params` `BC_train`), loaded natively into PyTorch without TensorFlow or Ray RLlib ([`results_human_bc_zsc.json`](./results_human_bc_zsc.json)).

### Panel A — Zero-Shot Coordination with Held-Out Neural Human Proxy (`H_proxy = BC_test`, `N = 20` episodes/layout, both seats)

`H_proxy` is trained on 100% of UC Berkeley CHAI's held-out human-human gameplay trials (`2019_hh_trials_test.pickle`) following `behavior_cloning_tf2.py` (`[64, 64]` ReLU on raw `featurize_state` vectors, `ReduceLROnPlateau`). `HX` uses **0 human labels, 0 priors, and 0 scalar reward fitting**:

| Layout | Official `PPO_SP` Self-Play | Official `BC_train + H_proxy` | Official `PPO_SP + H_proxy` | Official `PPO_BC + H_proxy` | **`HX (0-Prior) + H_proxy`** | **vs. Official `PPO_BC`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 224.0 | 57.0 ± 5.7 | 91.0 ± 7.6 | 134.0 ± 5.1 | **146.0 ± 5.3** | **+9.0%** |
| `asymmetric_advantages` | 444.0 | 52.0 ± 11.0 | 112.0 ± 17.2 | 134.0 ± 10.7 | **274.0 ± 7.0** | **+104.5% (2.04×)** |
| `coordination_ring` | 236.0 | 18.0 ± 3.5 | 50.0 ± 2.3 | 59.0 ± 3.7 | **71.0 ± 6.1** | **+20.3%** |
| `forced_coordination` | 176.0 | 8.0 ± 2.7 | 17.0 ± 5.9 | **30.0 ± 5.7** | 28.0 ± 7.2 | tied within 0.3 SE |
| `counter_circuit_o_1order` | 160.0 | 22.0 ± 3.8 | 8.0 ± 2.3 | 64.0 ± 5.5 | **80.0 ± 4.8** | **+25.0%** |
| **5-Layout Mean (`100` eps/method)** | **248.0** | **31.40** | **55.60** | **84.20** | **119.80** | **+42.3% (`2.15× PPO_SP`, `3.82× BC`)** |

### Panel B — Cross-Play with CHAI's Official `BC_train` (`N = 10` episodes/layout, both seats)

Note that CHAI's official `PPO_BC` (`Rllib*BC`) was explicitly trained for `13.2M–15.6M` steps *in-distribution* against this exact `BC_train` network, whereas `HX` is 100% zero-shot:

| Layout | Official `BC_train + BC_train` | Official `PPO_SP + BC_train` | Official `PPO_BC + BC_train` *(In-Dist)* | **`HX (0-Shot) + BC_train`** |
| :--- | ---: | ---: | ---: | ---: |
| `cramped_room` | 78.0 ± 10.5 | 122.0 ± 4.7 | **158.0 ± 5.5** | 136.0 ± 9.3 |
| `asymmetric_advantages` | 100.0 ± 13.0 | 86.0 ± 20.0 | 210.0 ± 15.6 | **304.0 ± 11.9** |
| `coordination_ring` | 64.0 ± 5.8 | 102.0 ± 7.6 | **134.0 ± 5.2** | 124.0 ± 7.8 |
| `forced_coordination` | 4.0 ± 2.7 | 10.0 ± 4.5 | **78.0 ± 9.6** | 52.0 ± 11.2 |
| `counter_circuit_o_1order` | 34.0 ± 5.2 | 26.0 ± 5.2 | 82.0 ± 9.2 | **100.0 ± 7.3** |
| **5-Layout Mean (`50` eps/method)** | **56.00** | **69.20** | **132.40** | **143.20** *(beats in-dist `PPO_BC`)* |

---

## 2. Official 15-Layout `AgentEvaluator` Suite (`horizon = 400`)

All trajectories pass `AgentEvaluator.check_trajectories(...)` with **0 illegal actions** and **0 vertex or edge-swap collisions** ([`results.json`](./results.json)).

### Part A — NeurIPS 2019 Canonical Suite (`old_dynamics=True`)

| Layout | `Random` | `GreedyHuman` | Published `PPO_SP` | Official BAIR `PPO_SP` | **`HX + GreedyHuman` (ZSC)** | **`HX + HX` (Self-Play)** | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 0.0 | 200.0 | 236.0 | 224.0 | **236.7** | **260** | **0** |
| `asymmetric_advantages` | 6.7 | 280.0 | 376.0 | 444.0 | **336.7** | **480** | **0** |
| `coordination_ring` | 0.0 | 0.0 | 216.0 | 236.0 | **213.3** | **280** | **0** |
| `forced_coordination` | 0.0 | 0.0 | 172.0 | 176.0 | **96.7** *(193.3 supplier)* | **280** | **0** |
| `counter_circuit_o_1order` | 0.0 | 20.0 | 192.0 | 160.0 | **180.0** | **240** | **0** |
| **Classic 5 Mean** | **1.3** | **100.0** | **238.4** | **248.0** | **212.7** | **308.0** | **0** |

### Part B — Overcooked-AI v2 Multi-Recipe & Bonus Suite (`old_dynamics=False`)

In `old_dynamics=False` (explicit pot-cook interaction + onion/tomato multi-ingredient recipes + bonus orders), upstream `overcooked_ai`'s `GreedyHumanModel` crashes (`AssertionError`) on **8 / 8** multi-recipe layouts (fixed in our upstream PR to `HumanCompatibleAI/overcooked_ai`). Unspecialized `HXOvercookedAgent` achieves **4.50× empirical Human-Human mean**:

| Layout | Upstream `GreedyHuman` | Human-Human 2020 Mean | Human-Human Max | **`HX + HX`** | **vs. Human Mean** | Collisions |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `counter_circuit` | CRASHED | 169.8 | 327 | **884** | **5.20×** | **0** |
| `asymmetric_advantages_tomato` | CRASHED | 246.8 | 486 | **858** | **3.48×** | **0** |
| `cramped_corridor` | CRASHED | 186.3 | 475 | **944** | **5.07×** | **0** |
| `soup_coordination` | CRASHED | 241.4 | 460 | **858** | **3.55×** | **0** |
| `marshmallow_experiment` | CRASHED | 291.2 | 630 | **1,008** | **3.46×** | **0** |
| `marshmallow_experiment_coordination` | CRASHED | 158.1 | 408 | **882** | **5.58×** | **0** |
| `inverse_marshmallow_experiment` | CRASHED | 164.7 | 378 | **756** | **4.59×** | **0** |
| `you_shall_not_pass` | CRASHED | 164.5 | 379 | **1,114** | **6.77×** | **0** |
| **v2 Multi-Recipe 8-Layout Mean** | **0 / 8 run** | **202.9** | **442.9** | **913.0** | **4.50×** | **0** |

---

## 3. Standalone Zero-GCC, Zero-Libc Linux x86-64 ELF64 Binary (`#build-loop`)

[`overcooked-loop.hypercubical`](./overcooked-loop.hypercubical) (recorded in `avikj/hyperactivity` at `experiments/overcooked/overcooked-loop.hypercubical`) compiles directly via `build-loop-plan` (`lib/elf.hypercubical`) into a **`995,872`-byte standalone static ELF64 binary** ([`overcooked-hx`](./overcooked-hx)):

- **Zero C compiler, zero `libc`, zero dynamic linker**: emits raw x86-64 machine instructions + Linux `read`/`write`/`exit` syscalls directly from cubical type theory after conversion checking (`1,336,236,506` interaction steps, `3,335 passed, 0 failed`).
- **Branchless 64-bit hardware kernel**: executes monotone 4-bit `PartnerStandpoint` fiber refinement (`oc-i64-fiber-step`), Top-2×2 conflict-masked comparative-advantage assignment (`oc-i64-assign-best`), and 3×3 vertex/edge-swap collision-free joint step selection (`oc-i64-safe-joint-act` via parallel bit-plane `ctz4`) at **`6,368.6` frames/sec (`157.0 µs/tick`)** through [`hx_elf_driver.py`](./hx_elf_driver.py).

---

## 4. Reproducing Everything Locally

```bash
# 1. Verify standalone zero-libc ELF64 binary over 50,000 frames
python3 hx_elf_driver.py

# 2. Run the 15-layout official AgentEvaluator benchmark
python3 benchmark_overcooked.py

# 3. Run the head-to-head zero-shot coordination evaluation against CHAI's official pre-trained BAIR models
python3 benchmark_human_bc_zsc.py
```

---

## License

Copyright (c) 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).
Licensed under the **[Hyperactive Anti-Capitalist Commons & Commercial License v1.0](./LICENSE)**.
