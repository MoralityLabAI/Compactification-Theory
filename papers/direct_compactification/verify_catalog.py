"""Offline bibliography structure and cross-link validator for papers/direct_compactification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlparse

VALID_THEMES = {
    "mechanistic_intervention",
    "pruning_low_rank",
    "lattice_quantization",
    "approximation_solvers",
    "looped_recurrence",
    "mdl_pac_bayes",
    "pareto_evaluation",
}

VALID_TRACKS = {
    "A_WEIGHT_OPERATOR",
    "B_VISIT_COMPILED_CYBORG",
    "C_TRAJECTORY_DEPTH",
    "D_SLICE_RETENTION",
}


def verify(base_dir: Path | None = None) -> int:
    p = base_dir or Path(__file__).parent
    papers = json.loads((p / "catalog.json").read_text(encoding="utf-8"))
    assert len(papers) >= 50, f"expected >= 50 paper entries, got {len(papers)}"

    ids: set[str] = set()
    urls: set[str] = set()
    for entry in papers:
        assert set(entry) == {
            "id",
            "year",
            "authors",
            "title",
            "url",
            "theme",
            "connection",
            "kind",
            "env_tracks",
            "repo_bridges",
        }, f"unexpected keys in {entry.get('id')}: {set(entry)}"
        assert re.fullmatch(r"[a-z]+[0-9]{4}[a-z0-9]*", entry["id"]), f"bad id: {entry['id']}"
        assert entry["id"] not in ids, f"duplicate id: {entry['id']}"
        ids.add(entry["id"])

        assert 1965 <= entry["year"] <= 2026, f"year out of range: {entry['year']}"
        parsed = urlparse(entry["url"])
        assert parsed.scheme == "https" and parsed.netloc, f"invalid url: {entry['url']}"
        assert entry["url"] not in urls, f"duplicate url: {entry['url']}"
        urls.add(entry["url"])

        assert entry["theme"] in VALID_THEMES, f"invalid theme: {entry['theme']}"
        assert entry["kind"] in ("classic", "modern_bridge"), f"invalid kind: {entry['kind']}"
        assert len(entry["title"]) > 8 and len(entry["connection"]) > 20
        assert entry["env_tracks"] and all(t in VALID_TRACKS for t in entry["env_tracks"])
        assert entry["repo_bridges"] and all(isinstance(b, str) and b for b in entry["repo_bridges"])

    bib_text = (p / "REFERENCES.bib").read_text(encoding="utf-8")
    readme_text = (p / "README.md").read_text(encoding="utf-8")
    notes_text = (p / "READING_NOTES.md").read_text(encoding="utf-8")
    crosswalk_text = (p / "CROSSWALK.md").read_text(encoding="utf-8")

    assert bib_text.count("@misc{") == len(papers), "BibTeX entry count mismatch"
    for entry in papers:
        assert f"@misc{{{entry['id']}," in bib_text, f"missing bib entry: {entry['id']}"
        assert entry["url"] in readme_text, f"missing url in README.md: {entry['id']}"
        assert f"### {entry['id']} " in notes_text, f"missing reading note: {entry['id']}"

    # Key flagship anchors must appear in the crosswalk
    for anchor in (
        "doubleai2026compression",
        "cale2026reasoningcore",
        "vakde2026",
        "frankle2019lth",
        "tseng2024quipsharp",
        "serra2020lossless",
        "fonseca2006hso",
    ):
        assert anchor in crosswalk_text, f"missing anchor in CROSSWALK.md: {anchor}"

    return len(papers)


if __name__ == "__main__":
    n = verify()
    print(f"PASS: {n} direct-compactification paper entries verified")
