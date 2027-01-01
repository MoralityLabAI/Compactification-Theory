#!/usr/bin/env python3
"""Audit pinned CI-produced root receipts, not proof validity."""
import collections
import hashlib
import itertools
import json
import pathlib
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "grhc_native_manifest.json").read_text())
PINS = {
    "readable": ("c7c96d4a7e5f4e4b92647ecdaaaae971110918bf9f13916b5f7a70b94738081e", 15269850688),
    "compact": ("bcd3eb5188d653ff56577c2028e31e0134ca2a2483deea9d4237e258352fb102", 15270036223),
}
def require(ok, message):
    if not ok:
        raise ValueError(message)

def name(parts):
    return ".".join(str(x[1]) for x in parts)

def inspect(edition, archive):
    data = archive.read_bytes()
    digest, artifact = PINS[edition]
    require(hashlib.sha256(data).hexdigest() == digest, "CI archive digest mismatch")
    with zipfile.ZipFile(archive) as z:
        require(z.namelist() == [edition + ".json"], "unexpected artifact contents")
        require(z.infolist()[0].file_size <= 16 * 1024**2, "unexpected receipt size")
        d = json.loads(z.read(edition + ".json"))
    pin = MANIFEST["external_exports"][edition]
    cfg = MANIFEST["config"][edition]
    require(d["status"] == "hash_pinned_export_inspection", "probe status")
    require(d["input"]["sha256"] == pin["sha256_uncompressed"] and d["input"]["bytes"] == pin["bytes_uncompressed"], "export pin")
    require(d["inventory"]["meta"]["lean"]["version"] == "4.35.0" and d["inventory"]["meta"]["format"]["version"] == "3.1.0", "format/toolchain")
    require(d["root_names"] == cfg["roots"] and not d["missing_roots"], "missing or changed roots")
    rows = d["rows"]
    ids = {r["id"] for r in rows}
    labels = {r["id"]: name(r["name"]) for r in rows}
    require(len(rows) == len(ids) == len(cfg["roots"]), "root uniqueness")
    require([labels[i] for i in d["root_ids"]] == cfg["roots"], "root identity")
    require(d["limits"]["depth"] == 0 and d["limits"]["hard_cap"]["cap"] <= 6 * 1024**3 and d["limits"]["hard_cap"]["swap"] == 0, "cap")
    require(not d["summary"]["missing_declarations"], "missing declarations")
    require(not d["summary"]["complete_exported_graph"], "expected incomplete root graph")
    def refs(r, k):
        return {x["id"] for x in r[k]["constants"] + r[k]["projection_types"]}
    allrefs, stats = {}, []
    for r in rows:
        require(r["depth"] == 0 and r["kind"] == "thm", "unexpected root kind")
        require(not r["structural_links"] and not refs(r, "recursor_rules"), "unexpected group edges")
        t, v = refs(r, "type"), refs(r, "value")
        allrefs[r["id"]] = t | v
        stats.append({
            "name": labels[r["id"]],
            "type_nodes": r["type"]["expression_nodes"],
            "body_nodes": r["value"]["expression_nodes"],
            "type_refs": len(t), "body_refs": len(v), "shared_refs": len(t & v),
            "union_refs": len(t | v),
            "root_body_edges": sorted(labels[i] for i in v & ids),
        })
    boundary = set.union(*allrefs.values()) - ids
    require(boundary == set(d["summary"]["boundary"]), "boundary mismatch")
    visits = sum(r["type_nodes"] + r["body_nodes"] for r in stats)
    require(visits == d["summary"]["expression_visits"], "visit mismatch")
    require(d["limits"]["index_bytes"] == 12*d["inventory"]["names"]+20*d["inventory"]["expressions"], "index size mismatch")
    counts = collections.Counter(i for s in allrefs.values() for i in s if i not in ids)
    hist = dict(sorted(collections.Counter(counts.values()).items()))
    # Abstract unit-size interface model. A selected root can be evaluated once
    # when its selected predecessors are ready. Each external constant handle
    # is loaded at first use and held to last use. It is an opaque handle here:
    # loading/verification of its declaration and body are outside this model.
    schedules = []
    for order in itertools.permutations(sorted(ids)):
        done, live, peak = set(), set(), 0
        for v in order:
            if not allrefs[v] & ids <= done:
                break
            live |= allrefs[v] - ids
            require(allrefs[v] <= live, "live frontier invalid")
            peak = max(peak, len(live)+1)
            done.add(v)
            live.add(v)
            needed = set.union(*(allrefs[u] for u in ids-done)) if ids-done else set()
            live &= needed
        else:
            schedules.append((peak, tuple(labels[v] for v in order)))
    lower = max(len(s)+1 for s in allrefs.values())
    require(schedules and min(schedules)[0] >= lower, "schedule bound")
    main = allrefs[d["root_ids"][0]] - ids
    others = set.union(*(allrefs[i] for i in ids-{d["root_ids"][0]}))
    return {
        "artifact_id": artifact, "zip_sha256": digest, "input": d["input"],
        "inventory": d["inventory"], "limits": d["limits"], "roots": stats,
        "expression_visits": visits, "body_visits": sum(r["body_nodes"] for r in stats),
        "unique_boundary": len(boundary), "boundary_use_histogram": hist,
        "main_only_external_refs": len(main-others),
        "main_shared_external_refs": len(main&others),
        "unit_interface": {"legal_orders": len(schedules), "local_lower_bound": lower,
            "optimal_peak": min(schedules)[0], "worst_peak": max(schedules)[0],
            "optimal_order": list(min(schedules)[1])},
    }

def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python grhc_root_comparison.py readable-root-refs.zip compact-root-refs.zip")
    results = {e: inspect(e, pathlib.Path(p)) for e,p in zip(PINS, sys.argv[1:])}
    print(json.dumps({
        "schema":"grhc-root-comparison-v1", "ci_run":46160776232, "results":results,
        "scope":"Pinned selected direct expression references; unit interface proxy excludes dependency internals and kernel costs."
    }, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
