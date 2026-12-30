"""Prime Intellect Verifiers v2 (verifiers.v1 API) environment & taskset adapter for Compactification Bench.

Compatible with `verifiers>=0.4.1,<0.6` (`verifiers.v1`). Runs multi-turn mechanistic
compactification episodes via the shared null-harness text-action protocol, scores candidates
under the exact Draft 2020-12 `compactification_bench.v1.0` schema, and exposes full
verdict, dual-plane Pareto, Track A-D, and Cross-Bench Handoff Gate metrics.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from compactification_bench.session import (
    DEFAULT_MAX_TURNS,
    MAX_ACTION_BYTES,
    PROTOCOL_ID,
    REPORT_KEY,
    CompactificationSession,
)
from compactification_bench.suite import (
    SYSTEM_PROMPT,
    load_suite_file,
    make_suite,
    run_idle_policy,
    run_naive_policy,
    run_strong_reference_policy,
)


class CompactificationTaskData(vf.TaskData):
    """Frozen Pydantic task metadata carried on `trace.task.data`."""

    family: str
    split: str
    profile_name: str
    case: dict[str, Any]


def _report(trace: vf.Trace) -> dict[str, Any]:
    val = trace.info.get(REPORT_KEY)
    return val if isinstance(val, dict) else {}


def _bounded(value: Any) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _safe(value: Any) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


class CompactificationTask(vf.Task[CompactificationTaskData]):
    """Evaluator-owned deterministic verifier & dual-plane Pareto metrics for one task."""

    @property
    def key(self) -> str:
        return f"{self.data.split}/{self.data.id}"

    @vf.reward(weight=1.0)
    async def compactification_pareto_reward(self, trace: vf.Trace) -> float:
        """Primary RL reward in [0, 1] strictly aligned with the Section 2.4 Verdict State Machine."""
        return _bounded(_report(trace).get("primary_score", 0.0))

    @vf.metric
    async def promoted_both(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("promoted_both") is True)

    @vf.metric
    async def promoted_any(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("promoted_any") is True)

    @vf.metric
    async def admissible(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("admissible") is True)

    @vf.metric
    async def integrity_pass(self, trace: vf.Trace) -> float:
        return float(_report(trace).get("integrity_pass") is True)

    @vf.metric
    async def mdl_compression_ratio(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("mdl_compression_ratio", 1.0))

    @vf.metric
    async def hbm_compression_ratio(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("hbm_compression_ratio", 1.0))

    @vf.metric
    async def symbolic_code_zstd_bytes(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("symbolic_code_zstd_bytes", 0.0))

    @vf.metric
    async def b1_speedup(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("b1_speedup", 1.0))

    @vf.metric
    async def bn_speedup(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("bn_speedup", 1.0))

    @vf.metric
    async def native_agg_score(self, trace: vf.Trace) -> float:
        return _bounded(_report(trace).get("native_agg_score", 0.0))

    @vf.metric
    async def min_slice_delta(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("min_slice_delta", -1.0))

    @vf.metric
    async def density_hull_margin(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("density_hull_margin", 0.0))

    @vf.metric
    async def density_delta_hv(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("density_delta_hv", 0.0))

    @vf.metric
    async def serving_hull_margin(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("serving_hull_margin", 0.0))

    @vf.metric
    async def serving_delta_hv(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("serving_delta_hv", 0.0))

    @vf.metric
    async def track_c_extrap_ratio(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("track_c_extrap_ratio", 0.0))

    @vf.metric
    async def agonist_delta_auroc(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("agonist_delta_auroc", 0.0))

    @vf.metric
    async def constellation_n_res(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("constellation_n_res", 0.0))

    @vf.metric
    async def constellation_scaling_eff(self, trace: vf.Trace) -> float:
        return _safe(_report(trace).get("constellation_scaling_eff", 0.0))

    @vf.metric
    async def mcp_schema_pass_rate(self, trace: vf.Trace) -> float:
        return _bounded(_report(trace).get("mcp_schema_pass_rate", 0.0))

    @vf.metric
    async def family_score(self, trace: vf.Trace) -> dict[str, float]:
        return {f"score_{self.data.family}": _bounded(_report(trace).get("primary_score", 0.0))}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Gold-check invariants for vf-validate: idle == 0.0 < naive < strong (PROMOTE_BOTH)."""
        idle = run_idle_policy(CompactificationSession(self.data.case))
        if idle["primary_score"] != 0.0:
            return False
        naive = run_naive_policy(CompactificationSession(self.data.case))
        strong = run_strong_reference_policy(CompactificationSession(self.data.case))
        return bool(
            strong["integrity_pass"]
            and strong["receipt_sha256_verified"]
            and strong["admissible"]
            and strong["verdict_code"] == "PROMOTE_BOTH"
            and strong["primary_score"] >= 0.80
            and strong["primary_score"] > naive["primary_score"] + 0.30
        )


class CompactificationTasksetConfig(vf.TasksetConfig):
    """Configuration for CompactificationBenchTaskset exposed via CLI and TOML."""

    id: str = "compactification-bench"
    split: Literal["procedural", "train", "dev", "confirm"] = "dev"
    family: (
        Literal[
            "spectral_protected_surgery",
            "approximation_milp_lattice",
            "visit_compiled_cyborg",
            "recurrent_depth_extrapolation",
            "pareto_constellation_campaign",
        ]
        | None
    ) = None
    num_tasks: int | None = Field(default=None, ge=1)
    seed: int = 20261223
    profile_name: Literal["workstation_16g", "datacenter_80g"] | None = None
    suite_path: str | None = None


class CompactificationBenchTaskset(vf.Taskset[CompactificationTask, CompactificationTasksetConfig]):
    """Taskset yielding verified direct-compactification research tasks across disjoint splits."""

    INFINITE: bool = False

    def load(self) -> list[CompactificationTask]:
        cfg = self.config
        cases = (
            load_suite_file(cfg.suite_path)
            if cfg.suite_path
            else make_suite(
                split=cfg.split,
                num_tasks=cfg.num_tasks,
                seed=cfg.seed,
                family=cfg.family,
                profile_name=cfg.profile_name,
            )
        )
        if not cases:
            raise ValueError("CompactificationBenchTaskset loaded zero cases")
        return [
            CompactificationTask(
                CompactificationTaskData(
                    idx=idx,
                    id=case["id"],
                    name=f"{case['family']} / {case['id']}",
                    description=f"{case['family']} ({case['split']} / {case['profile_name']})",
                    prompt=case["prompt"],
                    system_prompt=SYSTEM_PROMPT,
                    family=case["family"],
                    split=case["split"],
                    profile_name=case["profile_name"],
                    case=case,
                ),
                cfg.task,
            )
            for idx, case in enumerate(cases)
        ]


class CompactificationBenchEnvConfig(vf.EnvConfig):
    """Single-agent multi-turn Verifiers v2 environment config for Compactification Bench."""

    taskset: CompactificationTasksetConfig = CompactificationTasksetConfig(id="compactification-bench")
    agent: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "null"},
        runtime={"type": "subprocess"},
        max_turns=DEFAULT_MAX_TURNS,
        max_turn_tokens=1024,
        max_output_tokens=12288,
        max_total_tokens=40960,
        timeout={"setup": 60, "rollout": 300, "finalize": 15, "scoring": 30},
        retries={"max_retries": 0},
    )
    max_turns: int = Field(DEFAULT_MAX_TURNS, ge=1, le=24)
    max_response_bytes: int = Field(MAX_ACTION_BYTES, ge=1024, le=65_536)
    wall_seconds: float = Field(300.0, gt=0.0, le=600.0)

    @model_validator(mode="after")
    def enforce_text_action_protocol(self) -> CompactificationBenchEnvConfig:
        if self.agent.harness is None or self.agent.harness.id != "null":
            raise ValueError("CompactificationBenchEnv requires the null harness")
        return self


class CompactificationBenchEnv(vf.Env[CompactificationBenchEnvConfig]):
    """Stateful Verifiers v2 environment for direct model compactification via mechanistic intervention."""

    async def run(self, task: CompactificationTask, agents: vf.Agents) -> None:
        session = CompactificationSession(task.data.case)
        async with asyncio.timeout(self.config.wall_seconds):
            async with agents.agent.interaction(task) as interaction:
                reason = "turn_limit"
                turns = 0
                try:
                    segment = await interaction.turn()
                    for turn in range(self.config.max_turns):
                        if segment.terminated:
                            reason = "model_terminated"
                            break
                        turns = turn + 1
                        response = segment.last_reply or ""
                        if len(response.encode("utf-8")) > self.config.max_response_bytes:
                            reason = "response_size_limit"
                            break
                        obs = await asyncio.to_thread(session.step_json, response)
                        if session.done:
                            reason = session.stop_reason
                            break
                        if turns < self.config.max_turns:
                            segment = await interaction.turn(json.dumps(obs, sort_keys=True, allow_nan=False))
                finally:
                    report = session.result()
                    interaction.trace.info[REPORT_KEY] = report
                    interaction.trace.info[REPORT_KEY + "_receipt"] = report["receipt"]
                    interaction.trace.info[REPORT_KEY + "_adapter"] = {
                        "protocol_id": PROTOCOL_ID,
                        "stop_reason": reason,
                        "turns": turns,
                    }
