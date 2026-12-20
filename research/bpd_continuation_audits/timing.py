"""Descriptive CPU timings for a synchronous four-output task. Run locally."""

import json
import platform
import statistics
from random import Random
from time import get_clock_info, perf_counter_ns

import pilot as p

REPEATS = 16
TRIALS = 81


def execute(model, records, width, shared):
    start = perf_counter_ns()
    hits = sum(p.rollout(model, packed, width, shared) == expected
               for packed, expected in records)
    return perf_counter_ns() - start, hits


def measure():
    rng = Random(343)
    rows = []
    for seed in p.SEEDS:
        model = p.fit(seed)[0]
        arms = [(name, width) for name in ("full", "same") for width in p.WIDTHS]
        records = {}
        for name, width in arms:
            shared = name == "same"
            tasks = list(p.SAME * 27 if shared else p.FULL)
            records[name, width] = [(p.encode(x, width, shared), p.target(x)) for x in tasks]
            execute(model, records[name, width][:3], width, shared)
        for repeat in range(REPEATS):
            rng.shuffle(arms)
            for name, width in arms:
                ns, hits = execute(model, records[name, width], width, name == "same")
                rows.append([seed, repeat, name, width, ns, hits])
    summary = []
    for name in ("full", "same"):
        for width in p.WIDTHS:
            subset = [(elapsed, hits) for _, _, arm, w, elapsed, hits in rows
                      if (arm, w) == (name, width)]
            times = [ns / TRIALS / 1000 for ns, _ in subset]
            quartiles = statistics.quantiles(times, n=4, method="inclusive")
            summary.append({"panel": name, "width": width,
                            "perfect_blocks": sum(h == TRIALS for _, h in subset),
                            "blocks": len(subset), "q1_median_q3_us_per_trial":
                            [round(t, 3) for t in quartiles]})
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "timer": get_clock_info("perf_counter").implementation,
            "trials_per_block": TRIALS, "repeats": REPEATS, "summary": summary,
            "columns": ["seed", "repeat", "panel", "width", "ns_per_block", "joint_hits"],
            "raw": rows}


if __name__ == "__main__":
    print(json.dumps(measure(), separators=(",", ":")))
