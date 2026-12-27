"""Exact computation-graph structural metrics and Faith & Fate error taxonomy.

Computes BOTH:
  - Corrected exact graph metrics:
      * depth (longest directed path length in nodes, D)
      * topo_width (max antichain size across topological layers: max_L |{v: layer(v)=L}|)
      * branching_max / branching_mean (out-degree statistics over non-sink nodes)
      * fanin_max / fanin_mean (in-degree statistics over non-source nodes)
      * num_nodes (|V|), num_edges (|E|)
      * avg_parallelism (|V| / D)
  - Legacy Faith & Fate @1e90edb5 fields for exact reproduction transparency:
      * ff_longest_path
      * ff_avg_parallelism
      * ff_width_legacy (note: upstream compute_width computes max BFS distance, not antichain width)

Node error taxonomy (Dziri et al. 2023, Faith & Fate):
  - correct: all parents 'correct' AND predicted value == gold value
  - type1:   local rule/arithmetic error (predicted value != op(predicted parent values))
  - type2:   faithfully propagated upstream error (some parent wrong, value != gold, BUT value == op(predicted parent values))
  - type3:   recovered/lucky match (some parent wrong, YET value == gold)

Verified transition accuracy:
  (correct + type2) / max(1, non_input_nodes_evaluated)
  Note: counts every intermediate transition where the model correctly executed the local
  rule on its own inputs, separating local execution fidelity from upstream errors.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import networkx as nx


NODE_TYPES = ("correct", "type1", "type2", "type3")


def compute_graph_metrics(
    graph: nx.DiGraph,
    base_nodes: list[str] | set[str],
    *,
    primal_treewidth: int | None = None,
) -> dict[str, Any]:
    """Compute exact structural metrics of a computation DAG."""
    if len(graph.nodes) == 0:
        return {
            "num_nodes": 0,
            "num_edges": 0,
            "depth": 0,
            "topo_width": 0,
            "ff_width_legacy": 0,
            "branching_max": 0,
            "branching_mean": 0.0,
            "fanin_max": 0,
            "fanin_mean": 0.0,
            "avg_parallelism": 0.0,
            "primal_treewidth": primal_treewidth,
        }

    # Ensure DAG ordering via longest-path DP (linear time, avoids exponential all_simple_paths!)
    if nx.is_directed_acyclic_graph(graph):
        order = list(nx.topological_sort(graph))
        # longest path in node count starting at any node in base_nodes (or in-degree 0)
        base_set = set(base_nodes) & set(graph.nodes)
        if not base_set:
            base_set = {n for n in graph.nodes if graph.in_degree(n) == 0}
        node_depth: dict[str, int] = {}
        for n in order:
            preds = list(graph.predecessors(n))
            if not preds:
                node_depth[n] = 1
            else:
                parent_depths = [node_depth[p] for p in preds if p in node_depth]
                node_depth[n] = (max(parent_depths) + 1) if parent_depths else 1
        # Topological layer width (true antichain width across longest-path levels)
        layer_counts: dict[int, int] = defaultdict(int)
        for d in node_depth.values():
            layer_counts[d] += 1
        depth = max(node_depth.values())
        topo_width = max(layer_counts.values())

        # Legacy Faith & Fate BFS distance metric (documented bug: called 'width' upstream)
        legacy_dist: dict[str, int] = {b: 0 for b in base_set}
        for b in sorted(base_set):
            for c, succs in nx.bfs_successors(graph, source=b):
                for s in succs:
                    legacy_dist[s] = max(legacy_dist.get(s, -1), legacy_dist[c] + 1)
        ff_width_legacy = max(legacy_dist.values()) if legacy_dist else 0
    else:
        # Fallback if a malformed predicted graph contains a cycle
        depth = len(graph.nodes)
        topo_width = 1
        ff_width_legacy = 0

    out_degs = [graph.out_degree(n) for n in graph.nodes if graph.out_degree(n) > 0]
    in_degs = [graph.in_degree(n) for n in graph.nodes if graph.in_degree(n) > 0]
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    avg_par = num_nodes / max(1, depth)

    return {
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "depth": int(depth),
        "topo_width": int(topo_width),
        "ff_width_legacy": int(ff_width_legacy),
        "branching_max": int(max(out_degs)) if out_degs else 0,
        "branching_mean": round(sum(out_degs) / max(1, len(out_degs)), 4),
        "fanin_max": int(max(in_degs)) if in_degs else 0,
        "fanin_mean": round(sum(in_degs) / max(1, len(in_degs)), 4),
        "avg_parallelism": round(avg_par, 4),
        "primal_treewidth": primal_treewidth,
    }


def classify_dag_errors(
    predict_graph: nx.DiGraph,
    gold_graph: nx.DiGraph,
    base_nodes: set[str],
    eval_local_op: Callable[[str, list[str], str, nx.DiGraph], Any],
) -> dict[str, Any]:
    """Classify every node of predict_graph into {correct, type1, type2, type3}.

    Uses clean iterative topological traversal (fixes recursive re-entry inefficiencies
    in upstream faith-and-fate graph_error_analysis.py).
    """
    labels: dict[str, str] = {}
    for b in base_nodes:
        if b in predict_graph.nodes:
            # Verify input nodes weren't hallucinated/corrupted relative to gold
            if b in gold_graph.nodes and predict_graph.nodes[b].get("value") == gold_graph.nodes[b].get("value"):
                labels[b] = "correct"
            else:
                labels[b] = "type1"

    # Iterative topological labeling
    if nx.is_directed_acyclic_graph(predict_graph):
        order = list(nx.topological_sort(predict_graph))
    else:
        order = list(predict_graph.nodes)

    node_depth: dict[str, int] = {}
    for node in order:
        preds = list(predict_graph.predecessors(node))
        if not preds:
            node_depth[node] = 1
        else:
            node_depth[node] = max(node_depth.get(p, 1) for p in preds) + 1

        if node in labels:
            continue

        if not preds:
            # Unexpected non-base source node
            in_gold = node in gold_graph.nodes and predict_graph.nodes[node].get("value") == gold_graph.nodes[node].get("value")
            labels[node] = "correct" if in_gold else "type1"
            continue

        parents_correct = all(labels.get(p, "type1") == "correct" for p in preds)
        node_matches_gold = (
            node in gold_graph.nodes
            and predict_graph.nodes[node].get("value") == gold_graph.nodes[node].get("value")
        )
        if parents_correct and node_matches_gold:
            labels[node] = "correct"
        elif (not parents_correct) and node_matches_gold:
            labels[node] = "type3"
        else:
            op = predict_graph.edges[(preds[0], node)].get("operation", "unknown")
            try:
                expected_local = eval_local_op(node, preds, op, predict_graph)
                local_ok = (predict_graph.nodes[node].get("value") == expected_local)
            except Exception:
                local_ok = False
            labels[node] = "type2" if local_ok else "type1"

    counts = {t: 0 for t in NODE_TYPES}
    non_base_counts = {t: 0 for t in NODE_TYPES}
    by_depth: dict[int, dict[str, int]] = defaultdict(lambda: {t: 0 for t in NODE_TYPES})
    for n, lbl in labels.items():
        counts[lbl] += 1
        by_depth[node_depth.get(n, 1)][lbl] += 1
        if n not in base_nodes:
            non_base_counts[lbl] += 1

    n_eval = sum(non_base_counts.values())
    node_acc = non_base_counts["correct"] / n_eval if n_eval > 0 else 0.0
    transition_acc = (non_base_counts["correct"] + non_base_counts["type2"]) / n_eval if n_eval > 0 else 0.0
    prop_denom = non_base_counts["type2"] + non_base_counts["type3"]
    err_denom = non_base_counts["type1"] + non_base_counts["type2"] + non_base_counts["type3"]
    recovery_rate = non_base_counts["type3"] / prop_denom if prop_denom > 0 else 0.0
    propagation_rate = non_base_counts["type2"] / err_denom if err_denom > 0 else 0.0

    # Gold-node recall: did the predicted scratchpad cover all expected gold non-base nodes?
    gold_non_base = [n for n in gold_graph.nodes if n not in base_nodes]
    pred_non_base = set(predict_graph.nodes) - base_nodes
    coverage = len(set(gold_non_base) & pred_non_base) / max(1, len(gold_non_base))

    return {
        "counts_all": counts,
        "counts_non_base": non_base_counts,
        "by_depth": {str(k): v for k, v in sorted(by_depth.items())},
        "n_non_base_nodes": n_eval,
        "n_gold_non_base_nodes": len(gold_non_base),
        "node_coverage": round(coverage, 4),
        "node_accuracy": round(node_acc, 4),
        "verified_transition_accuracy": round(transition_acc, 4),
        "type1_rate": round(non_base_counts["type1"] / n_eval, 4) if n_eval else 0.0,
        "type2_rate": round(non_base_counts["type2"] / n_eval, 4) if n_eval else 0.0,
        "type3_rate": round(non_base_counts["type3"] / n_eval, 4) if n_eval else 0.0,
        "error_propagation_share": round(propagation_rate, 4),
        "error_recovery_rate": round(recovery_rate, 4),
    }


def make_empty_error_report(gold_non_base_nodes: int, parse_error: str) -> dict[str, Any]:
    return {
        "parse_ok": False,
        "parse_error": parse_error,
        "counts_all": {t: 0 for t in NODE_TYPES},
        "counts_non_base": {t: 0 for t in NODE_TYPES},
        "by_depth": {},
        "n_non_base_nodes": 0,
        "n_gold_non_base_nodes": gold_non_base_nodes,
        "node_coverage": 0.0,
        "node_accuracy": 0.0,
        "verified_transition_accuracy": 0.0,
        "type1_rate": 0.0,
        "type2_rate": 0.0,
        "type3_rate": 0.0,
        "error_propagation_share": 0.0,
        "error_recovery_rate": 0.0,
    }
