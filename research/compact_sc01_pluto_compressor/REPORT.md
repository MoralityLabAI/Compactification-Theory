# COMPACT-SC-01 — The Pluto Challenge: Headless StarCraft Compressor Benchmark & CPU-First Pilot

**Status:** Implemented in `environments/compactification_bench` (`compact_sc01.pluto_compressor.v1`)
**Branch:** `feat/compact-sc01-starcraft-pluto-compressor`
**Hardware Budget (Pilot):** CPU-only (`1` thread), Peak RSS `313.9–364.1 MB` (`< 0.4 GB` RAM), `0 MiB` GPU VRAM

---

## 1. Benchmark Architecture & OpenBW Headless Infrastructure

COMPACT-SC-01 integrates **The Pluto Challenge** directly into Compactification Bench with two strictly separated, non-conflating execution backends:

1. **Native OpenBW / BWAPI Headless Bridge (`openbw_native_bwapi`)**
   - Pinned upstream repositories: `OpenBW/openbw@4b046d5f65302b10cb0a745f0fecd37ec85b20a8` and `OpenBW/bwapi@38343b0263e7de72f4a7ab66d897a879b4a97802`.
   - Reproducible Linux/WSL2 headless build script (`-DOPENBW_ENABLE_UI=OFF`) and C++ BWAPI `AIModule` bridge enforcing 4 Hz cadence (`frame % 6 == 0`), 4-frame native latency, and strict fog-of-war:
     - [`openbw_bridge/build_openbw_headless.sh`](openbw_bridge/build_openbw_headless.sh)
     - [`openbw_bridge/compact_sc01_bwapi_bridge.cpp`](openbw_bridge/compact_sc01_bwapi_bridge.cpp)
   - Users supply original Brood War MPQ assets (`StarDat.mpq`, `BrooDat.mpq`, `patch_rt.mpq`) externally via `OPENBW_MPQ_DIR` and the compiled launcher via `OPENBW_BIN`.
2. **OpenBW-Protocol Headless RTS Simulator (`openbw_protocol_headless_sim`)**
   - Deterministic, CPU-only, `< 50 MB` RAM StarCraft: Brood War multi-front RTS environment implementing the exact Pluto interface:
     - All 3 races (`T`, `P`, `Z`), all 9 matchups (`TvT`..`ZvZ`), shared-weight race-conditioned observation tensors.
     - 4 Hz decision cadence (`6` Brood War frames/step at `24` fps) and `4`-frame action latency queue.
     - Strict fog-of-war partial observability (unseen enemy zones masked to zero; policies rely on internal recurrence to track enemy army and inferred tech).
     - 5 discrete Pluto-style action heads (`macro_economy`, `production`, `tactical_order`, `target_zone`, `stance_intensity`).
     - Training map pool (`Fighting_Spirit`, `Circuit_Breaker`, `Destination`, `Match_Point`) + strictly held-out evaluation maps (`Polypoid_HeldOut`, `Eclipse_HeldOut`).
     - Frozen 5-bot competitive pool (`1320–1500` Elo) + calibrated Reference Anchor (`1500` Elo).

> [!IMPORTANT]
> Every receipt records `engine_backend` and `openbw_provenance.evidence_label` (`native_openbw_games` vs `headless_protocol_sim_no_mpq`). Final `CERTIFIED_PARITY` is fail-closed unless both `games_played >= 10_000` and `native_openbw_verified == true`.

---

## 2. Parameter Divisions, 10M Nested Blueprint & Tournament Arms

- **Reference Anchor:** Pluto CoG 2026 (`315M` params, INT8, PPO self-play, no human demos, all 3 races shared weights, 4 Hz, 4-frame latency, 128-token cache, GRU + attention, 5 action heads, CPU inference).
- **8 Parameter Divisions:** `Reference` (`315M`, `1x`), `Heavyweight` (`100M`, `3.15x`), `Middleweight` (`32M`, `9.84x`), `Lightweight` (`10M`, `31.5x`), `Featherweight` (`3M`, `105x`), `Micro` (`1M`, `315x`), `Nano` (`100K`, `3,150x`), `Heuristic` (`0` learned params, `zstd -19` code billed separately).
- **10M Preferred Candidate Blueprint (Arm D):** Unit tokenizer (`0.5M`) + Spatial encoder (`1.5M`) + Shared recurrent reasoning core (`4.0M`) + Strategic memory (`1.0M`) + Tactical controller (`1.5M`) + Action heads (`1.0M`) + Value & auxiliary heads (`0.5M`) = `10.0M`, executing tactical reasoning every `6` frames, economic reasoning every `24` frames, strategic memory every `96` frames, plus adaptive recurrent depth under the 4 Hz latency budget.
- **Separate Leaderboards:** `independent_self_play` and `imitation_learning` (tracking `TinyPluto` as a prospective imitation baseline).

---

## 3. CPU-Only Pilot Results (`seed = 20261228`, `< 0.4 GB` RAM)

All runs executed on `1` CPU thread in `openbw_protocol_headless_sim`, evaluated across all 9 matchups (`18` pool games + `18` direct reference games on held-out maps = `36` games/arm), with full accounting ledgers and Draft 2020-12 SHA-256 sealed receipts:
- Self-play tournament receipt bundle: [`results/sc01_nano_selfplay_tournament.json`](results/sc01_nano_selfplay_tournament.json)
- Imitation tournament receipt bundle: [`results/sc01_nano_imitation_tournament.json`](results/sc01_nano_imitation_tournament.json)

### Track 1: `independent_self_play` (18 training episodes/arm on CPU)

| Arm | Model | Division | Learned Params | Code Bytes (`zstd -19`) | Total Exec Bytes | FLOPs / Step | Peak RSS (MB) | Train CPU (s) | Mean / p99 Latency (ms) | Energy (J/game) | Held-Out WR | Direct Ref WR [95% Wilson CI] | Pool Elo ($\Delta$) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | `arm_a_transformer_nano` | Nano | 54,397 | 0 | 54,397 | 816,864 | 327.5 | 30.8 | 3.91 / 15.49 | 8.29 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| B | `arm_b_cnn_gru_nano` | Nano | 61,637 | 0 | 61,637 | 382,608 | 318.0 | 18.7 | 1.92 / 13.36 | 4.89 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| C | `arm_c_basil_looped_nano` | Nano | 56,849 | 0 | 56,849 | 674,352 | 353.4 | 40.9 | 5.54 / 17.45 | 11.69 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| D | `arm_d_nested_multifreq_nano` | Nano | 90,304 | 0 | 90,304 | 1,058,288 | 352.2 | 33.5 | 5.08 / 16.86 | 9.93 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| F | `arm_f_heuristic_zero_param` | Heuristic | 0 | 788 | 788 | 0 | 313.9 | 0.0 | 0.61 / 7.27 | 3.22 | 0.704 | 0.778 [0.548, 0.910] | 1536.0 (+36.0) | `PROVISIONAL_DEV_PASS` |
| G | `arm_g_heuristic_residual_nano` | Nano | 17,894 | 788 | 18,682 | 35,040 | 319.1 | 20.3 | 2.29 / 14.69 | 6.98 | 0.704 | 0.778 [0.548, 0.910] | 1536.0 (+36.0) | `PROVISIONAL_DEV_PASS` |

### Track 2: `imitation_learning` (36 DAgger episodes/arm on CPU)

| Arm | Model | Division | Learned Params | Total Exec Bytes | FLOPs / Step | Peak RSS (MB) | Train CPU (s) | Mean / p99 Latency (ms) | Energy (J/game) | Held-Out WR | Direct Ref WR [95% Wilson CI] | Pool Elo ($\Delta$) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | `arm_a_transformer_nano` | Nano | 54,397 | 54,397 | 816,864 | 333.9 | 62.7 | 4.28 / 16.27 | 8.85 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| B | `arm_b_cnn_gru_nano` | Nano | 61,637 | 61,637 | 382,608 | 327.3 | 37.7 | 1.71 / 9.37 | 4.26 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| C | `arm_c_basil_looped_nano` | Nano | 56,849 | 56,849 | 674,352 | 356.0 | 59.1 | 4.97 / 16.32 | 10.17 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |
| D | `arm_d_nested_multifreq_nano` | Nano | 90,304 | 90,304 | 1,058,288 | 364.1 | 63.5 | 5.54 / 19.54 | 11.79 | 0.000 | 0.000 [0.000, 0.176] | 800.0 (-700.0) | `HOLD_BELOW_PARITY` |

### Key Empirical Findings

1. **Sub-400 MB CPU Footprint & >45x Real-Time 4 Hz Headroom:** All 6 architectures train and evaluate strictly on CPU within `313.9–364.1 MB` peak RSS, with `0.61–5.54 ms` mean step latency (`< 20 ms` p99 vs `250 ms` 4 Hz budget).
2. **Cold-Start Sample Complexity vs Hybrid Residual Scaffolding:** At an ultra-low CPU training budget (`18–36` episodes / `18–36` optimizer steps over a 5-head joint action space of `9,216` actions), pure from-scratch neural policies (`A`, `B`, `C`, `D`) do not yet reach competitive parity (`HOLD_BELOW_PARITY`), whereas Arm F (`788` `zstd -19` code bytes) and Arm G (`17,894` learned params + `788` code bytes = `18,682` total executable bytes) immediately clear the dev parity bar (`1536.0` Elo, `77.8%` direct win rate, lower 95% Wilson CI `0.548 >= 0.45`).
3. **Frontier & Compactification Rate $\kappa(t)$:** The self-play pilot establishes the initial qualifying learned frontier point $P^* = 17,894$ (`Arm G`) at `0.045` cumulative CPU-hours; subsequent automated research iterations (e.g., batched GPU self-play + Astra architecture search on `openbw_native_bwapi`) will populate multi-point $P^*(t)$ transitions to measure empirical $\kappa(t) = -d\log_2 P^*(t)/dt$.

---

## 4. Reproduction Commands

```bash
# Audit COMPACT-SC-01 spec, 10M blueprint, runnable arms, and OpenBW detection
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli sc01-audit

# Emit headless OpenBW build script & C++ BWAPI 4 Hz bridge
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli sc01-emit-openbw-bridge \
  --out-dir research/compact_sc01_pluto_compressor/openbw_bridge

# Run CPU-only Nano self-play tournament (< 400 MB RAM)
PYTHONPATH=environments/compactification_bench python -m compactification_bench.cli sc01-tournament \
  --arms A,B,C,D,F,G --scale nano --episodes 18 --games-per-matchup 2 --direct-ref-games 18 \
  --track independent_self_play --seed 20261228 --cpu-threads 1 \
  --out research/compact_sc01_pluto_compressor/results/sc01_nano_selfplay_tournament.json

# Run unit & integration tests
PYTHONPATH=environments/compactification_bench pytest environments/compactification_bench/tests/test_sc01_starcraft_compressor.py -v
```
