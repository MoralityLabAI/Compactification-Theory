"""Unit tests for Stagecraft NNT vs Serial TRM vs Disconnected-Cell ablation."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nnt_models import StagecraftTopologyModel, compute_cost_ledger, project_5gb_vram_table
from src.stagecraft_nnt_data import build_all_splits, collate_batch, score_legal_navigation


def test_splits_disjoint_and_oracle_scores_gold() -> None:
    sp = build_all_splits(n_train=12, n_test_id=8, n_test_ood_len=8, n_test_ood_topo=8)
    assert len(sp["train"]) == 12
    assert all(it["G"] in (3, 4) for it in sp["train"])
    assert all(it["G"] in (5, 6, 7) for it in sp["test_ood_length"])
    assert all(it["structure_id"] in ("red_proscenium", "automaton_promptbook") for it in sp["test_ood_topology"])
    for lst in sp.values():
        for it in lst:
            sc = score_legal_navigation(it, it["target_gates"], it["is_unsat"])
            assert sc["whole_seq_legal"] == 1.0


def test_matched_flops_and_length_equivariance() -> None:
    m_ser = StagecraftTopologyModel(arch="serial_trm", d_model=32, n_heads=4, rows=2, cols=4, ticks=2)
    m_dis = StagecraftTopologyModel(arch="nnt_disconnected", d_model=32, n_heads=4, rows=2, cols=4, ticks=2)
    m_nnt = StagecraftTopologyModel(arch="nnt_lowrank", d_model=32, n_heads=4, rows=2, cols=4, ticks=2, comm_rank=4)

    l_ser = compute_cost_ledger(m_ser, seq_len=16)
    l_dis = compute_cost_ledger(m_dis, seq_len=16)
    l_nnt = compute_cost_ledger(m_nnt, seq_len=16)
    assert l_ser["block_flops_per_sample"] == l_dis["block_flops_per_sample"] == l_nnt["block_flops_per_sample"]
    assert l_ser["shared_block_params"] == l_dis["shared_block_params"] == l_nnt["shared_block_params"]
    assert l_dis["comm_flops_per_sample"] == 0
    assert 0.0 < l_nnt["comm_flop_overhead_pct"] < 10.0

    # Length equivariance check: forward on G=3 then G=7 with identical weights
    sp = build_all_splits(n_train=4, n_test_id=4, n_test_ood_len=4, n_test_ood_topo=4)
    for split_name in ("train", "test_ood_length"):
        batch = collate_batch(sp[split_name])
        gl, ul = m_nnt(
            torch.tensor(batch["x"]),
            torch.tensor(batch["edge_type"]),
            torch.tensor(batch["valid_mask"]),
        )
        assert gl.shape[:2] == batch["x"].shape[:2]
        assert ul.shape == (len(sp[split_name]), 2)


def test_disconnected_has_zero_cross_cell_grad_nnt_has_nonzero() -> None:
    sp = build_all_splits(n_train=2, n_test_id=2, n_test_ood_len=2, n_test_ood_topo=2)
    batch = collate_batch(sp["train"])
    x = torch.tensor(batch["x"])
    e = torch.tensor(batch["edge_type"])
    vm = torch.tensor(batch["valid_mask"])

    m_dis = StagecraftTopologyModel(arch="nnt_disconnected", d_model=32, n_heads=4, rows=2, cols=4, ticks=2)
    m_nnt = StagecraftTopologyModel(arch="nnt_lowrank", d_model=32, n_heads=4, rows=2, cols=4, ticks=2, comm_rank=4)

    # Confirm disconnected has zero comm parameters and nnt receives gradient on v_down, u_up, edge_logits
    assert sum(p.numel() for p in m_dis.comm.parameters()) == 0
    gl, ul = m_nnt(x, e, vm)
    (gl.sum() + ul.sum()).backward()
    assert m_nnt.comm.v_down.weight.grad is not None and float(m_nnt.comm.v_down.weight.grad.abs().sum()) > 0.0
    assert m_nnt.comm.u_up.weight.grad is not None and float(m_nnt.comm.u_up.weight.grad.abs().sum()) > 0.0
    assert m_nnt.comm.edge_logits.grad is not None and float(m_nnt.comm.edge_logits.grad.abs().sum()) > 0.0

    table = project_5gb_vram_table()
    assert len(table) == 4 and table[-1]["cells"] == 64
