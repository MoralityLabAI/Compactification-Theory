"""Unit tests for STAGECRAFT-NNT-02 (layered/torus comm, cell-role/top-row readout, algo tasks, K=4 Stagecraft)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algo_tasks import build_algo_splits, collate_algo
from src.nnt02_models import NNT02Model, compute_cost_ledger, default_sup_ticks
from src.stagecraft_nnt02_data import (
    K_FIXED,
    NODE_FEAT_DIM,
    NUM_EDGE_TYPES,
    build_all_splits,
    collate_stagecraft,
    score_legal_navigation,
)


def test_algo_tasks_exact_and_length_equivariant() -> None:
    for task in ("addition", "sorting"):
        sp = build_algo_splits(task, n_train=8, n_id=4, n_ood=4)
        assert sp["train"][0]["length"] <= 12
        assert sp["test_ood_length"][0]["length"] >= 12
        for mode in ("mean", "top_row", "cell_role"):
            m = NNT02Model(
                in_dim=sp["in_dim"],
                num_bias_types=sp["num_bias_types"],
                out_classes=sp["out_classes"],
                arch="nnt_lowrank",
                d_model=32,
                n_heads=4,
                rows=2,
                cols=4,
                ticks=4,
                comm_rank=8,
                grid_mode="layered",
                readout_mode=mode,
                has_global_head=False,
            )
            for sname in ("train", "test_ood_length"):
                b = collate_algo(sp[sname], sp["in_dim"])
                outs = m(
                    torch.tensor(b["x"]),
                    torch.tensor(b["bias_type"]),
                    torch.tensor(b["valid_mask"]),
                    sup_ticks=default_sup_ticks(m.ticks),
                )
                assert isinstance(outs, list) and len(outs) == 4
                assert outs[-1][0].shape[:2] == b["x"].shape[:2]
                assert outs[-1][0].shape[-1] == sp["out_classes"]


def test_stagecraft_k4_disjoint_gold_and_unconfounded_ood_topo() -> None:
    sp = build_all_splits(n_train=16, n_test_id=8, n_test_ood_len=8, n_test_ood_topo=8)
    assert all(it["G"] in (4, 5) for it in sp["train"])
    assert all(it["G"] in (7, 8, 9, 10) for it in sp["test_ood_length"])
    assert all(it["G"] in (4, 5) for it in sp["test_ood_topology"])
    assert all(it["structure_id"] in ("red_proscenium", "automaton_promptbook") for it in sp["test_ood_topology"])
    for lst in sp.values():
        for it in lst:
            sc = score_legal_navigation(it, it["target_gates"], it["is_unsat"])
            assert sc["whole_seq_legal"] == 1.0


def test_matched_flops_symmetric_ds_and_comm_grads() -> None:
    m_ser = NNT02Model(in_dim=NODE_FEAT_DIM, num_bias_types=NUM_EDGE_TYPES, out_classes=K_FIXED, arch="serial_trm", d_model=32, rows=2, cols=4, ticks=8, has_global_head=True)
    m_dis = NNT02Model(in_dim=NODE_FEAT_DIM, num_bias_types=NUM_EDGE_TYPES, out_classes=K_FIXED, arch="nnt_disconnected", d_model=32, rows=2, cols=4, ticks=8, readout_mode="cell_role", has_global_head=True)
    m_nnt = NNT02Model(in_dim=NODE_FEAT_DIM, num_bias_types=NUM_EDGE_TYPES, out_classes=K_FIXED, arch="nnt_lowrank", d_model=32, rows=2, cols=4, ticks=8, comm_rank=8, grid_mode="layered", readout_mode="cell_role", has_global_head=True)

    l_ser = compute_cost_ledger(m_ser, seq_len=16, dtype_bytes=4)
    l_dis = compute_cost_ledger(m_dis, seq_len=16, dtype_bytes=4)
    l_nnt = compute_cost_ledger(m_nnt, seq_len=16, dtype_bytes=4)
    assert l_ser["total_block_calls"] == l_dis["total_block_calls"] == l_nnt["total_block_calls"] == 64
    assert l_ser["block_flops_per_sample"] == l_dis["block_flops_per_sample"] == l_nnt["block_flops_per_sample"]
    assert l_dis["comm_params"] == 0 and l_dis["comm_flops_per_sample"] == 0
    assert l_nnt["dtype_bytes"] == 4 and "persistent_state_mib" in l_nnt

    sp = build_all_splits(n_train=4, n_test_id=2, n_test_ood_len=2, n_test_ood_topo=2)
    b = collate_stagecraft(sp["train"])
    tl, gl = m_nnt(torch.tensor(b["x"]), torch.tensor(b["bias_type"]), torch.tensor(b["valid_mask"]))
    (tl.sum() + gl.sum()).backward()
    assert float(m_nnt.comm.v_down.weight.grad.abs().sum()) > 0.0
    assert float(m_nnt.comm.u_up.weight.grad.abs().sum()) > 0.0
    assert float(m_nnt.comm.edge_logits.grad.abs().sum()) > 0.0
    assert float(m_nnt.readout.cell_logits.grad.abs().sum()) > 0.0
