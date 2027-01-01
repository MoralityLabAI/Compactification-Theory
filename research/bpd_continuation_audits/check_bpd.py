"""Optional cross-check against a local copy of the pinned BPD v2 files."""

import hashlib
import sys
from pathlib import Path

import audit

COMMIT = "f0b81303995b429b9d60b3f73bf88cec59145df2"
SOURCE = {
    "v2/__init__.py": "dec15159902427faa982039e459750390cab0a7417bae7e271633c1877c913f0",
    "v2/composition.py": "69f578ee6667f765e814d36feeeba794bbee07201adee7f142db2098b55688f2",
    "v2/finite.py": "10a1d6056f5440f9fee16769e1cfe628deb1b26c888f9721ef4bb38e0dab3b5c",
    "v2/tests/test_finite.py": "c2f0c1ba11b21a7001f49a242e1c71ec38f209b7cbb4383eca798de58298d3e8",
}


def compare(root):
    for name, digest in SOURCE.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"unexpected source for {name} at {COMMIT}")
    sys.path.insert(0, str(root))
    from v2 import horizon_quotients, stable_quotient
    from v2.tests.test_finite import delayed_system

    system = delayed_system()
    chain = horizon_quotients(system, 12)
    stable = stable_quotient(system)
    total = 0
    for h, partition in enumerate(chain.partitions):
        if partition.blocks != audit.blocks(h):
            raise SystemExit(f"partition mismatch at horizon {h}")
        for s in system.states:
            word = ("advance",) * h
            expected = (audit.trace(s, h)[-1],)
            if not (
                system.observe(s, word)
                == chain.predict(s, word, horizon=h)
                == stable.predict(s, word)
                == expected
            ):
                raise SystemExit(f"readout mismatch at state {s}, horizon {h}")
            total += 1
    print(f"BPD {COMMIT} matched 4 SHA-256 digests, 13 partitions, {total} readouts.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -B -S check_bpd.py /path/to/BPD")
    compare(Path(sys.argv[1]).resolve())
