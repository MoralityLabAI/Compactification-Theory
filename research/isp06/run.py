"""Bounded offline ISP-06 exact experiment; writes a fresh receipt directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import time
from fractions import Fraction as F
from pathlib import Path

from .budgeted_reach import (
    ObservationProtocol,
    distance,
    distance_matrix,
    matched_column_bound,
    observed_columns,
    quotient,
    replay,
    signature,
    support_witness,
    transition_quotient,
)


def experiment() -> dict:
    strong = ((0, 0, 0), (1, 0, 0), (0, 1, 0))
    weak = ((0, 0, 0), (1, 0, 0), (0, F(1, 1024), 0))
    broken = ((0, 0, 0), (1, 0, 0), (0, 0, 0))
    readout, seed = ((0, 0, 1),), (1, 0, 0)
    rows = []
    replay_count = 0
    for degree in (0, 1, 2, 3):
        for budget in (F(0), F(1), F(1024)):
            protocol = ObservationProtocol(degree, budget, ((1,),))
            values = {name: signature(t, readout, seed, protocol)
                      for name, t in (("strong", strong), ("weak", weak), ("broken", broken))}
            for t in (strong, weak, broken):
                columns = observed_columns(t, readout, seed, degree)
                h, coefficients = support_witness(columns, (1,), budget)
                if replay(columns, coefficients, budget)[0] != h:
                    raise AssertionError("independent support witness failed")
                replay_count += 1
            a, b = observed_columns(strong, readout, seed, degree), observed_columns(weak, readout, seed, degree)
            rows.append({"degree": degree, "coefficient_l1_budget": str(budget),
                         "terminal_support": {key: str(value.values[0]) for key, value in values.items()},
                         "strong_weak_distance": str(distance(values["strong"], values["weak"])),
                         "matched_column_bound": str(matched_column_bound(a, b, budget)),
                         "classes": quotient(tuple(values.values()))["class_count"]})

    scalar_protocol = ObservationProtocol(0, F(1), ((1,),))
    scalar_signatures = [signature(((1,),), ((1,),), (x,), scalar_protocol) for x in (-2, -1, 0, 1, 2)]
    scalar_distances = distance_matrix(scalar_signatures)
    epsilon_counterexample = [scalar_distances[2][3], scalar_distances[3][4], scalar_distances[2][4]]
    shift = ((0, 0), (1, 0))
    states = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
    protocol = ObservationProtocol(1, F(1), ((1,),))
    sigs = [signature(shift, ((0, 1),), x, protocol) for x in states]
    dynamic_failure = transition_quotient(sigs, (0, 3, 4, 0, 0))
    full_protocol = ObservationProtocol(1, F(1), ((1, 0), (0, 1)))
    full_sigs = [signature(shift, ((1, 0), (0, 1)), x, full_protocol) for x in states]
    dynamic_success = transition_quotient(full_sigs, (0, 3, 4, 0, 0))
    checks = {
        "support_witnesses_replayed": replay_count == 36,
        "degree_one_terminal_observer_blind": all(row["classes"] == 1 for row in rows if row["degree"] < 2),
        "same_nilpotent_spectrum_separated": rows[7]["classes"] == 3,
        "weak_bridge_reaches_unit_support_at_budget_1024": rows[8]["terminal_support"]["weak"] == "1",
        "zero_distance_partition_has_three_sign_classes": quotient(scalar_signatures)["class_count"] == 3,
        "epsilon_relation_is_not_transitive": epsilon_counterexample == [1, 1, 2],
        "task_quotient_can_fail_dynamic_closure": dynamic_failure["commutes"] is False,
        "rich_observer_commutes_on_closed_domain": dynamic_success["commutes"] is True,
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {"schema": "isp06.budgeted-reach.v1", "evidence": "exact_finite_rational_experiment",
            "coefficient_budget_norm": "l1", "metric": "maximum_declared_support_difference",
            "all_operators_characteristic_polynomial": "z^3", "rows": rows,
            "checks": checks, "support_witnesses_replayed": replay_count,
            "epsilon_counterexample_distances": list(map(str, epsilon_counterexample)),
            "signed_scalar_quotient": quotient(scalar_signatures), "dynamic_failure": dynamic_failure,
            "dynamic_success": dynamic_success, "neural_checkpoints_evaluated": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be new or empty")
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    started = time.monotonic()
    receipt = experiment()
    receipt["elapsed_seconds"] = time.monotonic() - started
    receipt["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt["runtime"] = platform.python_version()
    receipt["resource_caps"] = {"address_space_bytes": 1024**3, "cpu_seconds": 20}
    receipt["source_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(Path(__file__).parent.glob("*.py"))}
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "summary.json"
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    (args.output / "manifest.json").write_text(json.dumps({"summary.json": hashlib.sha256(target.read_bytes()).hexdigest()},
                                                       indent=2) + "\n")
    print(json.dumps({"passed": len(receipt["checks"]), "witnesses": receipt["support_witnesses_replayed"],
                      "output": str(target)}, sort_keys=True))


if __name__ == "__main__":
    main()
