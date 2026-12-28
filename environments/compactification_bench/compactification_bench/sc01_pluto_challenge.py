"""COMPACT-SC-01 ("The Pluto Challenge") CPU trainer, evaluator, certification gate, and kappa(t) tracker.

Designed to run strictly on CPU within a small host RAM budget (<2 GB RSS), while enforcing:
- Separate leaderboards for `independent_self_play` vs `imitation_learning`
- All 9 StarCraft matchups (TvT..ZvZ) and strictly held-out maps
- Exact Wilson 95% confidence bounds and Elo estimation against the frozen bot pool
- Complete accounting ledger: executable bytes (weights + zstd-19 code), learned parameters,
  inference FLOPs/step, peak RSS (MB), training CPU-seconds/FLOPs, and energy per game (Joules)
- Empirical compactification rate: kappa(t) = -d log2 P*(t) / dt
- Draft 2020-12 JSON Schema validation and canonical SHA-256 receipt sealing
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from compactification_bench.sc01_models import (
    PLUTO_REFERENCE_SPEC,
    _BaseSC01Policy,
    build_sc01_model,
    classify_division,
    count_parameters,
    estimate_linear_conv_gru_flops,
)
from compactification_bench.sc01_openbw_harness import (
    ACTION_LATENCY_FRAMES,
    ALL_NINE_MATCHUPS,
    DECISION_HZ,
    FROZEN_BOT_POOL,
    HELDOUT_MAPS,
    REFERENCE_ANCHOR_BOT,
    TRAIN_MAPS,
    OpenBWHeadlessRTS,
    detect_openbw_environment,
)
from compactification_bench.scoring import seal_receipt, verify_receipt_sha256

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover
    Draft202012Validator = None  # type: ignore[assignment]
    FormatChecker = None  # type: ignore[assignment]

SCHEMA_VERSION_SC01 = "compact_sc01.pluto_compressor.v1"
_SC01_SCHEMA_PATH = Path(__file__).parent / "schemas" / "compact_sc01_pluto.v1.schema.json"
DEFAULT_CPU_TDP_WATTS = 28.0  # Conservative laptop/workstation CPU active power estimate for J/game


def get_process_rss_mb() -> float:
    """Measure current process resident set size (RSS) in MiB on Windows or Linux without external deps."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        hproc = get_proc()
        if get_mem(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
    else:  # pragma: no cover - Linux/macOS
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(usage / 1024.0, 2)
    return 0.0


def wilson_ci95(wins: float, n: int) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for binomial win rate."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = max(0.0, min(1.0, wins / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def estimate_elo_against_pool(opponent_results: list[tuple[float, float, int]]) -> float:
    """Maximum-likelihood Elo estimate given list of (opp_elo, score_sum, games) via Newton-Raphson."""
    elo = 1400.0
    for _ in range(30):
        grad = 0.0
        hess = 0.0
        for opp_elo, score_sum, games in opponent_results:
            if games <= 0:
                continue
            exp_p = 1.0 / (1.0 + 10.0 ** ((opp_elo - elo) / 400.0))
            grad += score_sum - games * exp_p
            hess -= games * exp_p * (1.0 - exp_p) * (math.log(10.0) / 400.0)
        if abs(hess) < 1e-12:
            break
        step = -grad / hess
        elo = max(800.0, min(2200.0, elo + max(-120.0, min(120.0, step))))
        if abs(step) < 1e-4:
            break
    return round(elo, 2)


def compute_compactification_rate(
    frontier_events: list[dict[str, Any]],
    reference_elo: float = 1500.0,
    elo_margin: float = 50.0,
) -> dict[str, Any]:
    """Compute P*(t) and empirical compactification rate kappa(t) = -d log2 P*(t) / dt.

    Each event in `frontier_events` has:
      - `expenditure_t`: cumulative research expenditure (e.g., CPU-hours, agent-hours, or kUSD)
      - `learned_parameters`: |theta_pi| (>0 for learned policies)
      - `pool_elo`: Elo(pi)
      - `model_name`: identifier
    """
    ordered = sorted(frontier_events, key=lambda e: float(e["expenditure_t"]))
    best_p: int | None = None
    trajectory: list[dict[str, Any]] = []
    for ev in ordered:
        t = float(ev["expenditure_t"])
        p = int(ev["learned_parameters"])
        elo = float(ev["pool_elo"])
        qualifies = elo >= (reference_elo - elo_margin) and p > 0
        if qualifies and (best_p is None or p < best_p):
            best_p = p
        trajectory.append(
            {
                "expenditure_t": t,
                "model_name": ev["model_name"],
                "candidate_parameters": p,
                "pool_elo": elo,
                "qualifies_parity": qualifies,
                "p_star": best_p,
                "log2_p_star": round(math.log2(best_p), 4) if best_p is not None else None,
            }
        )

    # Compute piecewise and overall empirical kappa(t) = -d log2 P*(t) / dt
    halving_rates: list[dict[str, Any]] = []
    prev_t: float | None = None
    prev_p: int | None = None
    for row in trajectory:
        p_star = row["p_star"]
        if p_star is None:
            continue
        if prev_p is not None and p_star < prev_p and row["expenditure_t"] > (prev_t or 0.0):
            dt = row["expenditure_t"] - prev_t  # type: ignore[operator]
            halvings = math.log2(prev_p / float(p_star))
            halving_rates.append(
                {
                    "from_t": prev_t,
                    "to_t": row["expenditure_t"],
                    "from_p_star": prev_p,
                    "to_p_star": p_star,
                    "parameter_halvings": round(halvings, 4),
                    "kappa_halvings_per_unit_t": round(halvings / dt, 4),
                }
            )
            prev_t = row["expenditure_t"]
            prev_p = p_star
        elif prev_p is None:
            prev_t = row["expenditure_t"]
            prev_p = p_star

    overall_kappa = 0.0
    if halving_rates:
        first_t = halving_rates[0]["from_t"]
        last_t = halving_rates[-1]["to_t"]
        first_p = halving_rates[0]["from_p_star"]
        last_p = halving_rates[-1]["to_p_star"]
        if last_t > first_t and last_p < first_p:
            overall_kappa = round(math.log2(first_p / float(last_p)) / (last_t - first_t), 4)

    return {
        "reference_elo": reference_elo,
        "elo_margin": elo_margin,
        "final_p_star": best_p,
        "overall_kappa_halvings_per_unit_t": overall_kappa,
        "transitions": halving_rates,
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# CPU-Only PPO Self-Play + Curriculum Trainer (Low RAM < 2 GB)
# ---------------------------------------------------------------------------


def train_sc01_policy_cpu(
    policy: _BaseSC01Policy,
    *,
    num_episodes: int = 36,
    max_steps: int = 120,
    lr: float = 2.5e-3,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    ppo_clip: float = 0.2,
    aux_coef: float = 0.15,
    entropy_coef: float = 0.015,
    leaderboard_track: str = "independent_self_play",
    seed: int = 20261228,
    cpu_threads: int = 2,
) -> dict[str, Any]:
    """Train a COMPACT-SC-01 policy strictly on CPU within a tight RAM budget."""
    torch.set_num_threads(max(1, cpu_threads))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    peak_rss = get_process_rss_mb()
    n_params = count_parameters(policy)
    flops_per_step = estimate_linear_conv_gru_flops(policy)
    total_env_steps = 0
    trace: list[dict[str, Any]] = []

    if n_params == 0:
        return {
            "training_cpu_seconds": 0.0,
            "training_flops_estimate": 0.0,
            "peak_rss_mb": peak_rss,
            "episodes_completed": 0,
            "trace": [],
        }

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.train()

    for ep in range(num_episodes):
        # Cycle all 9 matchups and training maps deterministically
        matchup = ALL_NINE_MATCHUPS[ep % len(ALL_NINE_MATCHUPS)]
        p0_race, p1_race = matchup[0], matchup[2]
        map_spec = TRAIN_MAPS[ep % len(TRAIN_MAPS)]
        opp_bot = FROZEN_BOT_POOL[ep % len(FROZEN_BOT_POOL)]

        env = OpenBWHeadlessRTS(
            p0_race=p0_race,
            p1_race=p1_race,
            map_spec=map_spec,
            max_steps=max_steps,
            seed=seed + ep * 31,
        )
        obs0, obs1 = env.reset()
        state = policy.init_state(1)

        ep_log_probs: list[torch.Tensor] = []
        ep_values: list[torch.Tensor] = []
        ep_entropies: list[torch.Tensor] = []
        ep_aux_losses: list[torch.Tensor] = []
        ep_imitation_losses: list[torch.Tensor] = []
        ep_rewards: list[float] = []

        for step_idx in range(max_steps):
            ent = torch.as_tensor(obs0["entities"], dtype=torch.float32).unsqueeze(0)
            spa = torch.as_tensor(obs0["spatial"], dtype=torch.float32).unsqueeze(0)
            sca = torch.as_tensor(obs0["scalars"], dtype=torch.float32).unsqueeze(0)
            aux_tgt = torch.as_tensor(obs0["aux_target"], dtype=torch.float32).unsqueeze(0)

            logits_list, val, aux_pred, state = policy.forward_step(ent, spa, sca, state, step_idx=step_idx)
            # Truncated BPTT every 16 steps to keep CPU RAM and backward cost bounded
            if (step_idx + 1) % 16 == 0 and state:
                state = {k: v.detach() for k, v in state.items()}

            chosen: list[int] = []
            step_lp = torch.zeros(1)
            step_ent = torch.zeros(1)
            for lg in logits_list:
                dist = torch.distributions.Categorical(logits=lg[0])
                a = dist.sample()
                chosen.append(int(a.item()))
                step_lp = step_lp + dist.log_prob(a)
                step_ent = step_ent + dist.entropy()

            if leaderboard_track == "imitation_learning":
                ref_act = REFERENCE_ANCHOR_BOT.act(obs0, step_idx)
                im_loss = sum(
                    F.cross_entropy(logits_list[h], torch.tensor([ref_act[h]], dtype=torch.long)) for h in range(5)
                )
                ep_imitation_losses.append(im_loss)
                # DAgger beta-mixing so student visits late-game tech/combat states on CPU budget
                beta = max(0.0, 0.75 * (1.0 - ep / float(max(1, num_episodes))))
                if float(rng.random()) < beta:
                    chosen = list(ref_act)

            opp_act = opp_bot.act(obs1, step_idx)
            (obs0, obs1), (r0, _), done, _ = env.step((chosen[0], chosen[1], chosen[2], chosen[3], chosen[4]), opp_act)

            ep_log_probs.append(step_lp.squeeze(0))
            ep_values.append(val.squeeze(0))
            ep_entropies.append(step_ent.squeeze(0))
            ep_aux_losses.append(F.mse_loss(aux_pred, aux_tgt))
            ep_rewards.append(r0)
            total_env_steps += 1
            if done:
                break

        # Compute GAE returns
        returns: list[float] = []
        gae = 0.0
        next_val = 0.0
        vals_np = [float(v.detach().item()) for v in ep_values]
        for t in reversed(range(len(ep_rewards))):
            delta = ep_rewards[t] + gamma * next_val - vals_np[t]
            gae = delta + gamma * gae_lambda * gae
            returns.insert(0, gae + vals_np[t])
            next_val = vals_np[t]

        ret_t = torch.tensor(returns, dtype=torch.float32)
        val_t = torch.stack(ep_values)
        lp_t = torch.stack(ep_log_probs)
        ent_t = torch.stack(ep_entropies)
        adv_t = ret_t - val_t.detach()
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

        # Clipped PPO-style surrogate (single on-policy epoch with stability clipping)
        ratio = torch.ones_like(lp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - ppo_clip, 1.0 + ppo_clip) * adv_t
        pg_loss = -(lp_t * torch.minimum(surr1, surr2)).mean()
        v_loss = 0.5 * F.mse_loss(val_t, ret_t)
        aux_loss = torch.stack(ep_aux_losses).mean()
        ent_bonus = ent_t.mean()

        loss = pg_loss + v_loss + aux_coef * aux_loss - entropy_coef * ent_bonus
        if ep_imitation_losses:
            # Online DAgger-style imitation objective (strictly tracked on imitation_learning leaderboard)
            loss = 2.0 * torch.stack(ep_imitation_losses).mean() + 0.25 * v_loss + aux_coef * aux_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        # Detach any recurrent state references
        state = {}
        cur_rss = get_process_rss_mb()
        peak_rss = max(peak_rss, cur_rss)
        if (ep + 1) % max(1, num_episodes // 6) == 0 or ep == num_episodes - 1:
            trace.append(
                {
                    "episode": ep + 1,
                    "matchup": matchup,
                    "winner": env.winner,
                    "total_reward": round(sum(ep_rewards), 3),
                    "loss": round(float(loss.detach().item()), 4),
                    "rss_mb": cur_rss,
                }
            )
        _ = rng.random()  # keep deterministic RNG stream aligned

    elapsed_s = max(1e-4, time.perf_counter() - t0)
    # Forward + backward approx 3x forward FLOPs per step
    training_flops = float(total_env_steps * flops_per_step * 3)
    policy.eval()
    return {
        "training_cpu_seconds": round(elapsed_s, 3),
        "training_flops_estimate": round(training_flops, 1),
        "peak_rss_mb": round(peak_rss, 2),
        "episodes_completed": num_episodes,
        "total_env_steps": total_env_steps,
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# CPU-Only Evaluation, Certification Gate & Canonical Receipt Builder
# ---------------------------------------------------------------------------


def evaluate_sc01_policy(
    policy: _BaseSC01Policy,
    *,
    games_per_matchup: int = 2,
    direct_ref_games: int = 18,
    max_steps: int = 150,
    seed: int = 20261228,
    cpu_threads: int = 1,
) -> dict[str, Any]:
    """Evaluate a policy on CPU across all 9 matchups, held-out maps, frozen pool, and reference anchor."""
    torch.set_num_threads(max(1, cpu_threads))
    policy.eval()

    matchup_scores: dict[str, list[float]] = {m: [] for m in ALL_NINE_MATCHUPS}
    heldout_scores: list[float] = []
    pool_tallies: dict[str, list[float]] = {b.style: [0.0, 0.0] for b in FROZEN_BOT_POOL}
    step_latencies_ms: list[float] = []
    game_wall_secs: list[float] = []

    game_idx = 0
    # 1. All 9 matchups across frozen bot pool (mixing train & held-out maps)
    for m in ALL_NINE_MATCHUPS:
        p0_race, p1_race = m[0], m[2]
        for g in range(games_per_matchup):
            opp = FROZEN_BOT_POOL[game_idx % len(FROZEN_BOT_POOL)]
            map_spec = (
                HELDOUT_MAPS[game_idx % len(HELDOUT_MAPS)]
                if g % 2 == 1
                else TRAIN_MAPS[game_idx % len(TRAIN_MAPS)]
            )
            env = OpenBWHeadlessRTS(
                p0_race=p0_race,
                p1_race=p1_race,
                map_spec=map_spec,
                max_steps=max_steps,
                seed=seed + 1000 + game_idx,
            )
            obs0, obs1 = env.reset()
            state = policy.init_state(1)
            gt0 = time.perf_counter()
            for step_idx in range(max_steps):
                st0 = time.perf_counter()
                a0, state = policy.act_np(obs0, state, step_idx=step_idx, deterministic=True)
                step_latencies_ms.append((time.perf_counter() - st0) * 1000.0)
                a1 = opp.act(obs1, step_idx)
                (obs0, obs1), _, done, _ = env.step(a0, a1)
                if done:
                    break
            game_wall_secs.append(time.perf_counter() - gt0)
            score = 1.0 if env.winner == 0 else (0.5 if env.winner is None else 0.0)
            matchup_scores[m].append(score)
            if map_spec.held_out:
                heldout_scores.append(score)
            pool_tallies[opp.style][0] += score
            pool_tallies[opp.style][1] += 1.0
            game_idx += 1

    # 2. Direct head-to-head against Reference Anchor across all 9 matchups & held-out maps
    direct_scores: list[float] = []
    for d in range(direct_ref_games):
        m = ALL_NINE_MATCHUPS[d % len(ALL_NINE_MATCHUPS)]
        map_spec = HELDOUT_MAPS[d % len(HELDOUT_MAPS)]
        env = OpenBWHeadlessRTS(
            p0_race=m[0],
            p1_race=m[2],
            map_spec=map_spec,
            max_steps=max_steps,
            seed=seed + 5000 + d,
        )
        obs0, obs1 = env.reset()
        state = policy.init_state(1)
        gt0 = time.perf_counter()
        for step_idx in range(max_steps):
            st0 = time.perf_counter()
            a0, state = policy.act_np(obs0, state, step_idx=step_idx, deterministic=True)
            step_latencies_ms.append((time.perf_counter() - st0) * 1000.0)
            a1 = REFERENCE_ANCHOR_BOT.act(obs1, step_idx)
            (obs0, obs1), _, done, _ = env.step(a0, a1)
            if done:
                break
        game_wall_secs.append(time.perf_counter() - gt0)
        score = 1.0 if env.winner == 0 else (0.5 if env.winner is None else 0.0)
        direct_scores.append(score)
        heldout_scores.append(score)
        pool_tallies[REFERENCE_ANCHOR_BOT.style][0] += score
        pool_tallies[REFERENCE_ANCHOR_BOT.style][1] += 1.0

    total_games = game_idx + direct_ref_games
    direct_wins = sum(direct_scores)
    direct_wr = direct_wins / float(max(1, direct_ref_games))
    ci_lo, ci_hi = wilson_ci95(direct_wins, direct_ref_games)

    elo_inputs = [
        (b.rated_elo, pool_tallies[b.style][0], int(pool_tallies[b.style][1])) for b in FROZEN_BOT_POOL
    ]
    pool_elo = estimate_elo_against_pool(elo_inputs)
    ref_elo = REFERENCE_ANCHOR_BOT.rated_elo
    mean_lat = float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0
    p99_lat = float(np.percentile(step_latencies_ms, 99)) if step_latencies_ms else 0.0
    mean_game_sec = float(np.mean(game_wall_secs)) if game_wall_secs else 0.0
    energy_j_per_game = round(mean_game_sec * DEFAULT_CPU_TDP_WATTS, 4)

    if total_games >= 10_000:
        tier = "finalist_10k"
    elif total_games >= 180:
        tier = "confirm_panel"
    else:
        tier = "dev_smoke"

    return {
        "certification_tier": tier,
        "games_played": total_games,
        "matchup_coverage": list(ALL_NINE_MATCHUPS),
        "matchup_win_rates": {m: round(float(np.mean(v)), 4) for m, v in matchup_scores.items()},
        "held_out_maps": [m.name for m in HELDOUT_MAPS],
        "held_out_map_win_rate": round(float(np.mean(heldout_scores)) if heldout_scores else 0.0, 4),
        "direct_reference_games": direct_ref_games,
        "direct_reference_win_rate": round(direct_wr, 4),
        "direct_reference_wilson_ci95_low": round(ci_lo, 4),
        "direct_reference_wilson_ci95_high": round(ci_hi, 4),
        "pool_elo": pool_elo,
        "reference_elo": ref_elo,
        "elo_delta_vs_reference": round(pool_elo - ref_elo, 2),
        "fog_of_war_equivalent": True,
        "decision_hz": DECISION_HZ,
        "action_latency_frames": ACTION_LATENCY_FRAMES,
        "cpu_threads": cpu_threads,
        "mean_step_latency_ms": round(mean_lat, 4),
        "p99_step_latency_ms": round(p99_lat, 4),
        "energy_per_game_joules": energy_j_per_game,
    }


def evaluate_pluto_certification_gate(
    eval_summary: dict[str, Any],
    openbw_prov: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate COMPACT-SC-01 parity certification gate with strict non-inflating tier verdicts."""
    all_nine = set(eval_summary["matchup_coverage"]) >= set(ALL_NINE_MATCHUPS)
    held_out = len(eval_summary["held_out_maps"]) >= 1
    ci_ok = float(eval_summary["direct_reference_wilson_ci95_low"]) >= 0.45
    elo_ok = float(eval_summary["elo_delta_vs_reference"]) >= -50.0
    fow_ok = bool(eval_summary["fog_of_war_equivalent"])
    hz_ok = float(eval_summary["decision_hz"]) <= 4.0 + 1e-9
    lat_ok = int(eval_summary["action_latency_frames"]) >= 4
    games_10k = int(eval_summary["games_played"]) >= 10_000
    native_openbw = bool(openbw_prov.get("mpq_assets_present")) and bool(
        openbw_prov.get("native_openbw_binary_present")
    )

    constraints_ok = all_nine and held_out and fow_ok and hz_ok and lat_ok
    performance_ok = ci_ok and elo_ok
    certified = constraints_ok and performance_ok and games_10k and native_openbw

    if not constraints_ok:
        verdict = "REJECT_CONSTRAINT_VIOLATION"
    elif certified:
        verdict = "CERTIFIED_PARITY"
    elif performance_ok:
        verdict = "PROVISIONAL_DEV_PASS"
    else:
        verdict = "HOLD_BELOW_PARITY"

    return {
        "all_nine_matchups_covered": all_nine,
        "held_out_maps_evaluated": held_out,
        "direct_matchup_ci95_ge_45": ci_ok,
        "pool_elo_within_50": elo_ok,
        "fog_of_war_parity": fow_ok,
        "action_frequency_le_4hz": hz_ok,
        "action_latency_ge_4_frames": lat_ok,
        "finalist_10k_games_met": games_10k,
        "native_openbw_verified": native_openbw,
        "certified_parity": certified,
        "verdict": verdict,
    }


def build_sc01_receipt(
    policy: _BaseSC01Policy,
    train_stats: dict[str, Any],
    eval_stats: dict[str, Any],
    *,
    run_id: str,
    seed: int = 20261228,
    leaderboard_track: str = "independent_self_play",
    weight_quantization: str = "INT8_REPORTED_FP32_CPU_TRAIN",
) -> dict[str, Any]:
    """Assemble and canonically SHA-256 seal a COMPACT-SC-01 receipt."""
    env_info = detect_openbw_environment()
    openbw_prov = {
        "openbw_repo": env_info["openbw_repo"],
        "openbw_commit": env_info["openbw_commit"],
        "bwapi_repo": env_info["bwapi_repo"],
        "bwapi_commit": env_info["bwapi_commit"],
        "mpq_assets_present": env_info["mpq_assets_present"],
        "native_openbw_binary_present": env_info["native_openbw_binary_present"],
        "evidence_label": env_info["evidence_label"],
    }

    n_params = count_parameters(policy)
    division = classify_division(n_params)
    comp_ratio = round(PLUTO_REFERENCE_SPEC["parameters"] / float(n_params), 2) if n_params > 0 else None
    # Report INT8 serialized weight bytes (1 byte/param) matching Pluto's INT8 quantization
    weight_bytes = n_params * 1
    code_bytes = policy.code_zstd19_bytes()
    flops_per_step = estimate_linear_conv_gru_flops(policy)

    eval_summary = {
        k: v
        for k, v in eval_stats.items()
        if k not in ("mean_step_latency_ms", "p99_step_latency_ms", "energy_per_game_joules")
    }
    cert_gate = evaluate_pluto_certification_gate(eval_summary, openbw_prov)

    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_SC01,
        "challenge_id": "COMPACT-SC-01",
        "run_id": run_id,
        "seed": seed,
        "leaderboard_track": leaderboard_track,
        "engine_backend": env_info["recommended_backend"],
        "openbw_provenance": openbw_prov,
        "division": division,
        "architecture_arm": policy.arm_id,
        "model_name": policy.model_name,
        "accounting_ledger": {
            "learned_parameters": n_params,
            "compression_ratio_vs_pluto": comp_ratio,
            "weight_bytes": weight_bytes,
            "weight_quantization": weight_quantization,
            "code_zstd19_bytes": code_bytes,
            "total_executable_bytes": weight_bytes + code_bytes,
            "inference_flops_per_step": flops_per_step,
            "peak_rss_mb": max(float(train_stats.get("peak_rss_mb", 0.0)), get_process_rss_mb()),
            "training_cpu_seconds": float(train_stats.get("training_cpu_seconds", 0.0)),
            "training_flops_estimate": float(train_stats.get("training_flops_estimate", 0.0)),
            "energy_per_game_joules": float(eval_stats.get("energy_per_game_joules", 0.0)),
            "mean_step_latency_ms": float(eval_stats.get("mean_step_latency_ms", 0.0)),
            "p99_step_latency_ms": float(eval_stats.get("p99_step_latency_ms", 0.0)),
        },
        "evaluation_summary": eval_summary,
        "certification_gate": cert_gate,
        "training_trace": train_stats.get("trace", []),
        "receipt_sha256": None,
    }
    return seal_receipt(receipt)


def validate_sc01_receipt(receipt: dict[str, Any]) -> tuple[list[str], bool]:
    """Validate receipt against Draft 2020-12 JSON Schema and verify canonical SHA-256 seal."""
    errors: list[str] = []
    if Draft202012Validator is not None and _SC01_SCHEMA_PATH.is_file():
        schema = json.loads(_SC01_SCHEMA_PATH.read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        errors = [f"{'/'.join(str(p) for p in e.path)}: {e.message}" for e in validator.iter_errors(receipt)]
    sha_ok = verify_receipt_sha256(receipt)
    return errors, sha_ok


def run_sc01_cpu_tournament(
    *,
    arms: tuple[str, ...] = ("A", "B", "C", "D", "F", "G"),
    scale: str = "nano",
    train_episodes: int = 36,
    games_per_matchup: int = 2,
    direct_ref_games: int = 18,
    leaderboard_track: str = "independent_self_play",
    seed: int = 20261228,
    cpu_threads: int = 2,
) -> dict[str, Any]:
    """Train & evaluate a multi-arm COMPACT-SC-01 tournament on CPU within <= 2 GB RAM."""
    receipts: list[dict[str, Any]] = []
    frontier_events: list[dict[str, Any]] = []
    cumulative_cpu_hours = 0.0

    for idx, arm in enumerate(arms):
        policy = build_sc01_model(arm, scale=scale)
        t_stats = train_sc01_policy_cpu(
            policy,
            num_episodes=train_episodes,
            leaderboard_track=leaderboard_track,
            seed=seed + idx * 101,
            cpu_threads=cpu_threads,
        )
        e_stats = evaluate_sc01_policy(
            policy,
            games_per_matchup=games_per_matchup,
            direct_ref_games=direct_ref_games,
            seed=seed + idx * 101,
            cpu_threads=1,
        )
        rec = build_sc01_receipt(
            policy,
            t_stats,
            e_stats,
            run_id=f"sc01-{scale}-arm-{arm.lower()}-{seed}",
            seed=seed + idx * 101,
            leaderboard_track=leaderboard_track,
        )
        receipts.append(rec)
        cumulative_cpu_hours += max(1e-5, rec["accounting_ledger"]["training_cpu_seconds"] / 3600.0)
        frontier_events.append(
            {
                "expenditure_t": round(cumulative_cpu_hours, 6),
                "learned_parameters": rec["accounting_ledger"]["learned_parameters"],
                "pool_elo": rec["evaluation_summary"]["pool_elo"],
                "model_name": rec["model_name"],
            }
        )

    kappa_report = compute_compactification_rate(
        frontier_events,
        reference_elo=REFERENCE_ANCHOR_BOT.rated_elo,
        elo_margin=50.0,
    )
    return {
        "schema": "compact_sc01.tournament_summary.v1",
        "challenge_id": "COMPACT-SC-01",
        "scale": scale,
        "leaderboard_track": leaderboard_track,
        "seed": seed,
        "cpu_threads": cpu_threads,
        "openbw_environment": detect_openbw_environment(),
        "compactification_rate_kappa": kappa_report,
        "receipts": receipts,
    }
