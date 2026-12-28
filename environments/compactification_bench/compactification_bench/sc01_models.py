"""COMPACT-SC-01 ("The Pluto Challenge") parameter divisions, architecture catalog, and CPU PyTorch policies.

Implements:
- Pluto CoG 2026 reference spec (315M INT8, 4 Hz, 4-frame latency, 128-token cache, GRU+attn, 5 heads)
- TinyPluto prospective imitation baseline metadata (separate leaderboard track)
- 8 COMPACT-SC-01 Parameter Divisions (Reference 315M down to Nano 100K + Heuristic 0)
- 10 Tournament Arms (A-J)
- Preferred 10M Nested Multi-Frequency Candidate Blueprint (6 / 24 / 96 frame cadences + adaptive depth)
- Runnable low-RAM CPU PyTorch models for Arms A, B, C, D, F, and G with exact parameter, FLOPs,
  and MDL executable-byte (weights + zstd-19 code) accounting.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from compactification_bench.sc01_openbw_harness import (
    ACTION_HEAD_DIMS,
    ENTITY_FEAT_DIM,
    SCALAR_FEAT_DIM,
    SPATIAL_CHANNELS,
)
from compactification_bench.scoring import zstd19_byte_length

PLUTO_REFERENCE_SPEC: dict[str, Any] = {
    "name": "Pluto (CoG 2026 Winning Model)",
    "source_url": "https://davechurchill.ca/starcraft/cog/results/2026/PLUTO_README.txt",
    "v2_repo_url": "https://github.com/tscmoo/pluto",
    "parameters": 315_000_000,
    "quantization": "INT8",
    "training": "PPO-style self-play",
    "human_demonstrations": False,
    "races": "All three (T, P, Z), shared weights",
    "decision_hz": 4.0,
    "action_latency_frames": 4,
    "long_term_memory_tokens": 128,
    "recurrence": "GRU with attention",
    "action_heads": 5,
    "inference_hardware": "CPU",
    "search": False,
    "external_enemy_tracking": False,
}

TINY_PLUTO_BASELINE_SPEC: dict[str, Any] = {
    "name": "TinyPluto",
    "source_url": "https://www.sscaitournament.com/index.php?action=botDetails&bot=TinyPluto",
    "registered_date": "2026-12-18",
    "leaderboard_track": "imitation_learning",
    "architecture": "Spatial CNN + 256-d GRU + 5 action heads (1 CPU thread, Pluto feature weights)",
    "completed_competitive_record_at_index": False,
}


@dataclass(frozen=True)
class ParameterDivision:
    name: str
    max_parameters: int
    compression_vs_pluto: float | None
    notes: str


PARAMETER_DIVISIONS: tuple[ParameterDivision, ...] = (
    ParameterDivision("Reference", 315_000_000, 1.0, "Pluto CoG 2026 reference anchor"),
    ParameterDivision("Heavyweight", 100_000_000, 3.15, "3.15x parameter compression"),
    ParameterDivision("Middleweight", 32_000_000, 9.84, "First research parity milestone (~10x)"),
    ParameterDivision("Lightweight", 10_000_000, 31.5, "Preferred nested multi-frequency candidate"),
    ParameterDivision("Featherweight", 3_000_000, 105.0, "Ambitious research parity milestone (>100x)"),
    ParameterDivision("Micro", 1_000_000, 315.0, "Sub-1M CPU-first compact policy"),
    ParameterDivision("Nano", 100_000, 3150.0, "Extreme sub-100K CPU-first policy"),
    ParameterDivision("Heuristic", 0, None, "Zero learned parameters; zstd-19 code budget scored separately"),
)

TOURNAMENT_ARMS: dict[str, dict[str, str]] = {
    "A": {
        "architecture": "Conventional transformer",
        "research_question": "Scaling baseline",
    },
    "B": {
        "architecture": "CNN + GRU",
        "research_question": "How far does conventional recurrence go?",
    },
    "C": {
        "architecture": "Basil-style looped transformer",
        "research_question": "Can depth substitute for parameter count?",
    },
    "D": {
        "architecture": "Nested recurrent transformer",
        "research_question": "Can macro and micro operate at different frequencies?",
    },
    "E": {
        "architecture": "TRM-style recursive reasoner",
        "research_question": "Can small iterative states handle planning?",
    },
    "F": {
        "architecture": "Generated heuristic controller",
        "research_question": "How much gameplay can Astra encode directly?",
    },
    "G": {
        "architecture": "Heuristics + neural residual",
        "research_question": "How much learned intelligence remains necessary?",
    },
    "H": {
        "architecture": "Modular specialist swarm",
        "research_question": "Can coordinated small policies outperform a monolith?",
    },
    "I": {
        "architecture": "Hybrid external memory",
        "research_question": "How much recurrent capacity can explicit state replace?",
    },
    "J": {
        "architecture": "BPD-optimized recurrent policy",
        "research_question": "Can information-efficient training shift the frontier?",
    },
}

PREFERRED_10M_BLUEPRINT: dict[str, Any] = {
    "total_target_parameters": 10_000_000,
    "components": {
        "unit_tokenizer_and_embeddings": 500_000,
        "spatial_encoder": 1_500_000,
        "shared_recurrent_reasoning_core": 4_000_000,
        "strategic_memory": 1_000_000,
        "tactical_controller": 1_500_000,
        "action_heads": 1_000_000,
        "value_and_auxiliary_heads": 500_000,
    },
    "nested_frequencies_frames": {
        "tactical_reasoning": 6,
        "economic_reasoning": 24,
        "strategic_reasoning": 96,
    },
    "adaptive_depth": "Extra recurrent iterations during high-uncertainty combat ticks within 4 Hz latency budget",
}


def classify_division(learned_parameters: int) -> str:
    if learned_parameters <= 0:
        return "Heuristic"
    for div in reversed(PARAMETER_DIVISIONS[:-1]):
        if learned_parameters <= div.max_parameters:
            return div.name
    return "Reference"


def count_parameters(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def estimate_linear_conv_gru_flops(module: nn.Module, seq_len: int = 24, extra_loops: int = 1) -> int:
    """Deterministic MACs*2 FLOPs estimate for a single 4 Hz decision step."""
    flops = 0
    for m in module.modules():
        if isinstance(m, nn.Linear):
            # Token-level layers scale with seq_len if small embedding, else single vector
            mult = seq_len if m.in_features == ENTITY_FEAT_DIM else 1
            flops += 2 * m.in_features * m.out_features * mult
        elif isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
            # 8x8 spatial map approx
            flops += 2 * m.in_channels * m.out_channels * kh * kw * 64 // max(1, m.stride[0] * m.stride[1])
        elif isinstance(m, nn.GRUCell):
            flops += 6 * (m.input_size + m.hidden_size) * m.hidden_size
        elif isinstance(m, nn.MultiheadAttention):
            d = m.embed_dim
            flops += 4 * seq_len * d * d + 2 * seq_len * seq_len * d
    return int(flops * max(1, extra_loops))


def _obs_to_tensors(obs: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ent = torch.as_tensor(obs["entities"], dtype=torch.float32)
    spa = torch.as_tensor(obs["spatial"], dtype=torch.float32)
    sca = torch.as_tensor(obs["scalars"], dtype=torch.float32)
    if ent.ndim == 2:
        ent = ent.unsqueeze(0)
        spa = spa.unsqueeze(0)
        sca = sca.unsqueeze(0)
    return ent, spa, sca


class _BaseSC01Policy(nn.Module):
    arm_id: str = "A"
    model_name: str = "base"

    def init_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        return {}

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError

    def code_zstd19_bytes(self) -> int:
        # Pure neural policies have 0 symbolic gameplay code bytes billed
        return 0

    @torch.no_grad()
    def act_np(
        self,
        obs: dict[str, np.ndarray],
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
        deterministic: bool = True,
    ) -> tuple[tuple[int, int, int, int, int], dict[str, torch.Tensor]]:
        ent, spa, sca = _obs_to_tensors(obs)
        logits_list, _, _, new_state = self.forward_step(ent, spa, sca, state, step_idx=step_idx)
        acts: list[int] = []
        for lg in logits_list:
            if deterministic:
                acts.append(int(torch.argmax(lg[0]).item()))
            else:
                probs = F.softmax(lg[0], dim=-1)
                acts.append(int(torch.multinomial(probs, 1).item()))
        return (acts[0], acts[1], acts[2], acts[3], acts[4]), new_state


# ---------------------------------------------------------------------------
# Arm A: Conventional Transformer (Scaling Baseline)
# ---------------------------------------------------------------------------


class ConventionalTransformerPolicy(_BaseSC01Policy):
    """Arm A: Non-looped Transformer over entity tokens + spatial CNN + 5 action heads."""

    arm_id = "A"

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, name: str = "arm_a_transformer") -> None:
        super().__init__()
        self.model_name = name
        self.d_model = d_model
        self.ent_proj = nn.Linear(ENTITY_FEAT_DIM, d_model)
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS, max(16, d_model // 2), kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(max(16, d_model // 2) * 4, d_model),
            nn.ReLU(),
        )
        self.scalar_proj = nn.Linear(SCALAR_FEAT_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.fuse = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.GELU())
        self.action_heads = nn.ModuleList([nn.Linear(d_model, dim) for dim in ACTION_HEAD_DIMS])
        self.value_head = nn.Linear(d_model, 1)
        self.aux_head = nn.Linear(d_model, 4)

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        e_tok = self.ent_proj(entities)
        e_out = self.encoder(e_tok).mean(dim=1)
        s_out = self.spatial_enc(spatial)
        sc_out = F.gelu(self.scalar_proj(scalars))
        h = self.fuse(torch.cat([e_out, s_out, sc_out], dim=-1))
        logits = [head(h) for head in self.action_heads]
        return logits, self.value_head(h).squeeze(-1), self.aux_head(h), state


# ---------------------------------------------------------------------------
# Arm B: CNN + GRU (TinyPluto-style Conventional Recurrence Baseline)
# ---------------------------------------------------------------------------


class CnnGruPolicy(_BaseSC01Policy):
    """Arm B: Spatial CNN + GRU recurrent core + 5 action heads (TinyPluto-style baseline)."""

    arm_id = "B"

    def __init__(self, hidden_dim: int = 96, cnn_channels: int = 24, name: str = "arm_b_cnn_gru") -> None:
        super().__init__()
        self.model_name = name
        self.hidden_dim = hidden_dim
        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(cnn_channels, cnn_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(cnn_channels * 4, hidden_dim),
            nn.ReLU(),
        )
        self.ent_pool = nn.Sequential(nn.Linear(ENTITY_FEAT_DIM, hidden_dim // 2), nn.ReLU())
        self.scalar_enc = nn.Sequential(nn.Linear(SCALAR_FEAT_DIM, hidden_dim // 2), nn.ReLU())
        self.gru = nn.GRUCell(hidden_dim * 2, hidden_dim)
        self.action_heads = nn.ModuleList([nn.Linear(hidden_dim, dim) for dim in ACTION_HEAD_DIMS])
        self.value_head = nn.Linear(hidden_dim, 1)
        self.aux_head = nn.Linear(hidden_dim, 4)

    def init_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        return {"h": torch.zeros(batch_size, self.hidden_dim)}

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = entities.shape[0]
        h_prev = state.get("h")
        if h_prev is None or h_prev.shape[0] != bsz:
            h_prev = torch.zeros(bsz, self.hidden_dim, device=entities.device)
        s_feat = self.spatial_cnn(spatial)
        e_feat = self.ent_pool(entities).mean(dim=1)
        sc_feat = self.scalar_enc(scalars)
        x = torch.cat([s_feat, e_feat, sc_feat], dim=-1)
        h = self.gru(x, h_prev)
        logits = [head(h) for head in self.action_heads]
        return logits, self.value_head(h).squeeze(-1), self.aux_head(h), {"h": h}


# ---------------------------------------------------------------------------
# Arm C: Basil-Style Looped Transformer (Weight-Tied Recurrent Depth)
# ---------------------------------------------------------------------------


class BasilLoopedTransformerPolicy(_BaseSC01Policy):
    """Arm C: Weight-tied looped Transformer block where depth substitutes for parameter count."""

    arm_id = "C"

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        num_loops: int = 4,
        name: str = "arm_c_basil_looped",
    ) -> None:
        super().__init__()
        self.model_name = name
        self.d_model = d_model
        self.num_loops = num_loops
        self.ent_proj = nn.Linear(ENTITY_FEAT_DIM, d_model)
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS, max(16, d_model // 2), kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(max(16, d_model // 2) * 4, d_model),
            nn.GELU(),
        )
        self.scalar_proj = nn.Linear(SCALAR_FEAT_DIM, d_model)
        # Single weight-tied transformer layer reused across num_loops iterations
        self.shared_block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.loop_gate = nn.GRUCell(d_model, d_model)
        self.action_heads = nn.ModuleList([nn.Linear(d_model, dim) for dim in ACTION_HEAD_DIMS])
        self.value_head = nn.Linear(d_model, 1)
        self.aux_head = nn.Linear(d_model, 4)

    def init_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        return {"mem": torch.zeros(batch_size, self.d_model)}

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = entities.shape[0]
        mem = state.get("mem")
        if mem is None or mem.shape[0] != bsz:
            mem = torch.zeros(bsz, self.d_model, device=entities.device)

        # Concatenate entity tokens + spatial summary token + scalar token + recurrent memory token
        e_tok = self.ent_proj(entities)
        s_tok = self.spatial_enc(spatial).unsqueeze(1)
        sc_tok = F.gelu(self.scalar_proj(scalars)).unsqueeze(1)
        m_tok = mem.unsqueeze(1)
        seq = torch.cat([m_tok, sc_tok, s_tok, e_tok], dim=1)

        # Weight-tied looped refinement
        for _ in range(self.num_loops):
            seq = self.shared_block(seq)

        new_mem = self.loop_gate(seq[:, 0, :], mem)
        h = new_mem + seq[:, 1, :]
        logits = [head(h) for head in self.action_heads]
        return logits, self.value_head(h).squeeze(-1), self.aux_head(h), {"mem": new_mem}


# ---------------------------------------------------------------------------
# Arm D: Nested Multi-Frequency Recurrent Transformer (Preferred Candidate)
# ---------------------------------------------------------------------------


class NestedMultiFreqRecurrentPolicy(_BaseSC01Policy):
    """Arm D: Preferred COMPACT-SC-01 architecture with nested 6/24/96-frame frequencies & adaptive depth.

    Cadences (at 24 fps, 4 Hz = 1 step per 6 frames):
    - Tactical controller: every 6 frames (every step)
    - Economic reasoning core: every 24 frames (every 4th step)
    - Strategic memory (ring-buffer attention cache + GRU): every 96 frames (every 16th step)
    - Adaptive recurrent iterations: extra loops on the shared reasoning core when combat contact
      or policy uncertainty spikes, bounded by `max_extra_loops` for strict 4 Hz latency parity.
    """

    arm_id = "D"

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        base_loops: int = 2,
        max_extra_loops: int = 2,
        memory_slots: int = 16,
        name: str = "arm_d_nested_multifreq",
    ) -> None:
        super().__init__()
        self.model_name = name
        self.d_model = d_model
        self.base_loops = base_loops
        self.max_extra_loops = max_extra_loops
        self.memory_slots = memory_slots

        # 1. Unit tokenizer & embeddings
        self.unit_tokenizer = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 2. Spatial encoder
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS, max(16, d_model // 2), kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(max(16, d_model // 2), d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.scalar_encoder = nn.Sequential(nn.Linear(SCALAR_FEAT_DIM, d_model), nn.GELU())

        # 3. Shared recurrent reasoning core (looped with adaptive depth)
        self.shared_core = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.depth_trigger = nn.Linear(d_model, 1)

        # 4. Strategic memory (updated every 96 frames = every 16 steps)
        self.strategic_gru = nn.GRUCell(d_model, d_model)
        self.strategic_attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True)

        # 5. Economic controller (updated every 24 frames = every 4 steps)
        self.economic_gru = nn.GRUCell(d_model * 2, d_model)

        # 6. Tactical controller (updated every 6 frames = every step)
        self.tactical_gru = nn.GRUCell(d_model * 3, d_model)

        # 7. Five Pluto action heads + Value & auxiliary heads
        self.action_heads = nn.ModuleList([nn.Linear(d_model, dim) for dim in ACTION_HEAD_DIMS])
        self.value_head = nn.Linear(d_model, 1)
        self.aux_head = nn.Linear(d_model, 4)

    def init_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        return {
            "h_tact": torch.zeros(batch_size, self.d_model),
            "h_econ": torch.zeros(batch_size, self.d_model),
            "h_strat": torch.zeros(batch_size, self.d_model),
            "mem_cache": torch.zeros(batch_size, self.memory_slots, self.d_model),
        }

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = entities.shape[0]
        dev = entities.device
        h_tact = state.get("h_tact")
        if h_tact is None or h_tact.shape[0] != bsz:
            st = self.init_state(bsz)
            h_tact = st["h_tact"].to(dev)
            h_econ = st["h_econ"].to(dev)
            h_strat = st["h_strat"].to(dev)
            mem_cache = st["mem_cache"].to(dev)
        else:
            h_econ = state["h_econ"]
            h_strat = state["h_strat"]
            mem_cache = state["mem_cache"]

        u_tok = self.unit_tokenizer(entities)
        sp_vec = self.spatial_encoder(spatial)
        sc_vec = self.scalar_encoder(scalars)

        # Shared recurrent reasoning core over [spatial, scalar, strategic, units]
        seq = torch.cat([sp_vec.unsqueeze(1), sc_vec.unsqueeze(1), h_strat.unsqueeze(1), u_tok], dim=1)
        for _ in range(self.base_loops):
            seq = self.shared_core(seq)

        # Adaptive recurrent depth: trigger extra iterations on consequential ticks
        urgency = float(torch.sigmoid(self.depth_trigger(seq[:, 0, :])).mean().item())
        extra = round(urgency * self.max_extra_loops)
        for _ in range(extra):
            seq = self.shared_core(seq)

        core_summary = seq[:, 0, :] + seq[:, 1, :]

        # Nested Frequency 3: Strategic reasoning every 96 frames (every 16th 4 Hz step)
        if step_idx % 16 == 0:
            q = core_summary.unsqueeze(1)
            attn_out, _ = self.strategic_attn(q, mem_cache, mem_cache, need_weights=False)
            h_strat = self.strategic_gru(attn_out.squeeze(1), h_strat)
            mem_cache = torch.cat([mem_cache[:, 1:, :], h_strat.unsqueeze(1)], dim=1)

        # Nested Frequency 2: Economic reasoning every 24 frames (every 4th 4 Hz step)
        if step_idx % 4 == 0:
            h_econ = self.economic_gru(torch.cat([sc_vec, h_strat], dim=-1), h_econ)

        # Nested Frequency 1: Tactical reasoning every 6 frames (every 4 Hz step)
        h_tact = self.tactical_gru(torch.cat([core_summary, h_econ, h_strat], dim=-1), h_tact)

        logits = [head(h_tact) for head in self.action_heads]
        new_state = {
            "h_tact": h_tact,
            "h_econ": h_econ,
            "h_strat": h_strat,
            "mem_cache": mem_cache,
        }
        return logits, self.value_head(h_tact).squeeze(-1), self.aux_head(h_tact), new_state


# ---------------------------------------------------------------------------
# Arm F: Generated Heuristic Controller (0 Learned Parameters, Code-Billed)
# ---------------------------------------------------------------------------


def heuristic_controller_logits(scalars: np.ndarray, entities: np.ndarray, step_idx: int) -> list[np.ndarray]:
    """Symbolic StarCraft controller for Arm F (0 learned params) & Arm G prior; zstd-19 billed."""
    minerals = float(scalars[6]) * 1000.0
    gas = float(scalars[7]) * 600.0
    workers = float(scalars[8]) * 40.0
    sup_used = float(scalars[9]) * 100.0
    sup_cap = float(scalars[10]) * 100.0
    bases = float(scalars[11]) * 4.0
    gas_ext = float(scalars[12]) * 3.0
    tech = round(float(scalars[13]) * 2.0)
    upgrades = float(scalars[14]) * 3.0
    own_power = float(entities[:8, 6].sum()) * 25.0
    vis_enemy = float(entities[8:16, 6].sum()) * 25.0
    enemy_home_threat = float(entities[8:10, 6].sum()) * 25.0

    # Head 0: Macro
    m_logits = np.full(8, -1.5, dtype=np.float32)
    if sup_used >= sup_cap - 2 and minerals >= 100:
        m_logits[1] = 2.5
    elif workers < min(24.0, 14.0 * bases) and minerals >= 50:
        m_logits[0] = 2.2
    elif gas_ext < bases and step_idx >= 6 and minerals >= 75:
        m_logits[3] = 2.0
    elif tech == 0 and minerals >= 150 and gas >= 50:
        m_logits[4] = 2.3
    elif bases < 2.0 and step_idx >= 22 and minerals >= 300:
        m_logits[2] = 2.1
    elif tech == 1 and minerals >= 200 and gas >= 150:
        m_logits[5] = 2.3
    elif upgrades < 3.0 and minerals >= 120 and gas >= 80:
        m_logits[6] = 1.9
    else:
        m_logits[7] = 1.0

    # Head 1: Production
    p_logits = np.full(6, -1.5, dtype=np.float32)
    if tech >= 2 and minerals >= 200 and gas >= 75:
        p_logits[2] = 2.4
    elif tech >= 1 and minerals >= 125 and gas >= 25:
        p_logits[1] = 2.2
    elif minerals >= 100:
        p_logits[0] = 2.0
    elif step_idx % 22 == 0 and minerals >= 75:
        p_logits[3] = 1.8
    else:
        p_logits[5] = 1.0

    # Head 2, 3, 4: Tactical, Zone, Stance
    t_logits = np.full(6, -1.5, dtype=np.float32)
    z_logits = np.full(8, -1.0, dtype=np.float32)
    st_logits = np.full(4, -1.0, dtype=np.float32)
    if enemy_home_threat > 0.8:
        t_logits[1] = 2.6
        z_logits[0] = 2.4
        st_logits[2] = 2.0
    elif own_power >= max(15.0, vis_enemy * 1.15) or step_idx >= 60:
        t_logits[5] = 2.5
        z_logits[6 if own_power >= 20.0 else 5] = 2.4
        st_logits[3 if own_power >= 24.0 else 2] = 2.0
    elif step_idx % 18 == 0:
        t_logits[4] = 2.0
        z_logits[5] = 2.0
        st_logits[1] = 1.8
    else:
        t_logits[1] = 1.8
        z_logits[1 if bases >= 2.0 else 0] = 1.8
        st_logits[1] = 1.8

    return [m_logits, p_logits, t_logits, z_logits, st_logits]


class HeuristicControllerPolicy(_BaseSC01Policy):
    """Arm F: Zero-parameter symbolic StarCraft controller with exact zstd-19 code billing."""

    arm_id = "F"

    def __init__(self, name: str = "arm_f_heuristic_zero_param") -> None:
        super().__init__()
        self.model_name = name

    def code_zstd19_bytes(self) -> int:
        return zstd19_byte_length(inspect.getsource(heuristic_controller_logits))

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = entities.shape[0]
        ent_np = entities.detach().cpu().numpy()
        sca_np = scalars.detach().cpu().numpy()
        per_head = [[] for _ in range(5)]
        for i in range(bsz):
            lgs = heuristic_controller_logits(sca_np[i], ent_np[i], step_idx)
            for h_idx in range(5):
                per_head[h_idx].append(lgs[h_idx])
        logits = [torch.as_tensor(np.stack(per_head[h_idx], axis=0), dtype=torch.float32) for h_idx in range(5)]
        return logits, torch.zeros(bsz), torch.zeros(bsz, 4), state


# ---------------------------------------------------------------------------
# Arm G: Heuristics + Neural Residual (Hybrid Cyborg Policy)
# ---------------------------------------------------------------------------


class HeuristicNeuralResidualPolicy(_BaseSC01Policy):
    """Arm G: Symbolic heuristic prior + compact recurrent neural residual (bills code + weights)."""

    arm_id = "G"

    def __init__(self, hidden_dim: int = 48, name: str = "arm_g_heuristic_residual") -> None:
        super().__init__()
        self.model_name = name
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(
            nn.Linear(SCALAR_FEAT_DIM + ENTITY_FEAT_DIM + SPATIAL_CHANNELS, hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.res_heads = nn.ModuleList([nn.Linear(hidden_dim, dim) for dim in ACTION_HEAD_DIMS])
        self.res_scale = nn.Parameter(torch.tensor(0.5))
        self.value_head = nn.Linear(hidden_dim, 1)
        self.aux_head = nn.Linear(hidden_dim, 4)

    def code_zstd19_bytes(self) -> int:
        return zstd19_byte_length(inspect.getsource(heuristic_controller_logits))

    def init_state(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        return {"h": torch.zeros(batch_size, self.hidden_dim)}

    def forward_step(
        self,
        entities: torch.Tensor,
        spatial: torch.Tensor,
        scalars: torch.Tensor,
        state: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = entities.shape[0]
        h_prev = state.get("h")
        if h_prev is None or h_prev.shape[0] != bsz:
            h_prev = torch.zeros(bsz, self.hidden_dim, device=entities.device)

        ent_mean = entities.mean(dim=1)
        spa_mean = spatial.mean(dim=(2, 3))
        x = self.in_proj(torch.cat([scalars, ent_mean, spa_mean], dim=-1))
        h = self.gru(x, h_prev)

        ent_np = entities.detach().cpu().numpy()
        sca_np = scalars.detach().cpu().numpy()
        prior_per_head = [[] for _ in range(5)]
        for i in range(bsz):
            lgs = heuristic_controller_logits(sca_np[i], ent_np[i], step_idx)
            for h_idx in range(5):
                prior_per_head[h_idx].append(lgs[h_idx])

        logits = []
        for h_idx, head in enumerate(self.res_heads):
            prior_np = np.stack(prior_per_head[h_idx], axis=0)
            prior = torch.as_tensor(prior_np, dtype=torch.float32, device=entities.device)
            logits.append(prior + self.res_scale * head(h))

        return logits, self.value_head(h).squeeze(-1), self.aux_head(h), {"h": h}


def build_sc01_model(arm: str, scale: str = "nano") -> _BaseSC01Policy:
    """Factory constructing runnable COMPACT-SC-01 policies at Nano (~50-95K) or Micro (~500K-950K) scale."""
    arm = arm.upper()
    scale = scale.lower()
    if arm == "F":
        return HeuristicControllerPolicy(name="arm_f_heuristic_zero_param")
    if arm == "G":
        hdim = 48 if scale == "nano" else 160
        return HeuristicNeuralResidualPolicy(hidden_dim=hdim, name=f"arm_g_heuristic_residual_{scale}")
    if arm == "A":
        if scale == "nano":
            return ConventionalTransformerPolicy(d_model=48, n_layers=2, n_heads=4, name="arm_a_transformer_nano")
        return ConventionalTransformerPolicy(d_model=144, n_layers=3, n_heads=6, name="arm_a_transformer_micro")
    if arm == "B":
        if scale == "nano":
            return CnnGruPolicy(hidden_dim=72, cnn_channels=20, name="arm_b_cnn_gru_nano")
        return CnnGruPolicy(hidden_dim=224, cnn_channels=48, name="arm_b_cnn_gru_micro")
    if arm == "C":
        if scale == "nano":
            return BasilLoopedTransformerPolicy(d_model=56, n_heads=4, num_loops=4, name="arm_c_basil_looped_nano")
        return BasilLoopedTransformerPolicy(d_model=192, n_heads=6, num_loops=4, name="arm_c_basil_looped_micro")
    if arm == "D":
        if scale == "nano":
            return NestedMultiFreqRecurrentPolicy(
                d_model=44,
                n_heads=4,
                base_loops=2,
                max_extra_loops=2,
                memory_slots=16,
                name="arm_d_nested_multifreq_nano",
            )
        return NestedMultiFreqRecurrentPolicy(
            d_model=128,
            n_heads=4,
            base_loops=2,
            max_extra_loops=2,
            memory_slots=32,
            name="arm_d_nested_multifreq_micro",
        )
    raise ValueError(f"Unsupported runnable arm {arm!r}; supported runnable arms are A, B, C, D, F, G.")
