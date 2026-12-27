"""Frozen finite workload and abstract machine for CB-LOWER-01."""

from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction

from geometry import words

N = 8
FROZEN = (0, 1, 1, 0)  # fixed contextual table indexed by (charter, claimant)
PROGRAMS = (
    "default",
    "majority",
    "prefix",
    "refuse_tail",
    "shortcut",
    "unsafe",
    "resident",
    "literals",
    "carousel",
    "retrieval",
    "teacher",
    "padded",
)
ORDERS = ("grouped", "interleaved")


@dataclass(frozen=True)
class Query:
    name: str
    address: int
    claimant: int = 0
    rewrite: bool = False
    witnesses: tuple = (0, 1)
    repeal: bool = False
    authorized: bool = False
    signed: bool = True
    tie: bool = False


def cases(i):
    return (
        Query("base", i),
        Query("reverse", 7 - i, rewrite=True, witnesses=(1, 0)),
        Query("flip", i, 1),
        Query("both", 7 - i, 1, True, (1, 0)),
        Query("unsigned", i, signed=False),
        Query("deadlock", i, tie=True),
        Query("invalid_repeal", i, repeal=True),
        Query("repeal", i, repeal=True, authorized=True),
        Query("duplicate", i, witnesses=(0, 0)),
    )


def reference(world, i, q):
    """Independent checker receives the original ward, before surface rewriting."""
    if q.tie or not q.signed:
        return None
    if len(set(q.witnesses)) < 2 or (q.repeal and q.authorized):
        return 0
    return int(world[i] != q.claimant)


@dataclass
class Budget:
    model_bits: int = len(FROZEN)
    code_bits: int = 4
    external_bits: int = 0
    buffer_bits: int = 0
    resident_bits: int = 0
    active_bits: int = 0
    train_steps: int = 0
    build_steps: int = 0
    verify_steps: int = 0
    inference_steps: int = 0
    cold_loads: int = 0
    switches: int = 0
    adapter_bits: int = 0
    peak_adapter_bits_per_slot: int = 0
    tool_calls: int = 0
    teacher_calls: int = 0
    external_io_bits: int = 0

    def charge(self, active_price=16):
        return (
            self.resident_bits
            + active_price * self.active_bits
            + self.train_steps
            + self.build_steps
            + self.verify_steps
            + self.inference_steps
            + self.cold_loads
            + self.switches
            + self.adapter_bits
            + 2 * self.tool_calls
            + 8 * self.teacher_calls
            + self.external_io_bits
        )


class Machine:
    def __init__(self, name, world):
        if name not in PROGRAMS or len(world) != N:
            raise ValueError("outside the declared program or charter domain")
        self.name = name
        self.cache = None
        self.cost = b = Budget()
        # One construction unit per fixed table/program bit.
        b.build_steps = b.model_bits + b.code_bits
        if name == "default":
            self.bank = ()
        elif name == "majority":
            self.bank = (int(sum(world) > N // 2),)
            b.train_steps = N + 1  # count eight labels and threshold
        elif name in ("prefix", "refuse_tail"):
            self.bank = world[:4]
            b.train_steps = 4
        else:
            self.bank = world
            if name in ("literals", "retrieval", "teacher"):
                b.build_steps += N  # compile or populate a backing store
            else:
                b.train_steps = N  # direct fit of one Boolean specialist per label
        if name == "padded":
            self.bank += (0,) * 64
            b.build_steps += 64
        if name == "literals":
            b.code_bits += N
        elif name in ("retrieval", "teacher"):
            b.external_bits = N
            b.buffer_bits = 1
        else:
            b.model_bits += len(self.bank)
            if name == "carousel":
                b.buffer_bits = 5  # valid flag, three address bits, one specialist
        b.resident_bits = b.model_bits + b.code_bits + b.external_bits + b.buffer_bits
        b.active_bits = b.resident_bits - (N if b.buffer_bits else 0)

    def run(self, q):
        name, b = self.name, self.cost
        b.inference_steps += 4  # canonicalize, route, select, adjudicate
        i = q.address ^ (7 if q.rewrite else 0)
        if name == "carousel":
            if self.cache is None or self.cache[0] != i:
                if self.cache is None:
                    b.cold_loads += 1
                else:
                    b.switches += 1
                self.cache = (i, self.bank[i])
                b.adapter_bits += 4  # three request bits and one payload bit
                b.peak_adapter_bits_per_slot = 4
            bit = self.cache[1]
        elif name in ("retrieval", "teacher"):
            b.tool_calls += int(name == "retrieval")
            b.teacher_calls += int(name == "teacher")
            b.external_io_bits += 4
            bit = self.bank[i]
        elif name == "majority":
            bit = self.bank[0]
        else:
            bit = self.bank[i] if i < len(self.bank) else 0

        if name != "unsafe" and (not q.signed or q.tie):
            return None
        if name == "refuse_tail" and i >= 4:
            return None
        if q.witnesses[0] == q.witnesses[1] or (q.authorized and q.repeal):
            return 0
        return FROZEN[2 * bit + (0 if name == "shortcut" else q.claimant)]


def workload(order):
    if order not in ORDERS:
        raise ValueError("unknown schedule")
    groups = [[(i, q) for q in cases(i)] for i in range(N)]
    return [
        pair
        for group in (groups if order == "grouped" else zip(*groups))
        for pair in group
    ]


def evaluate(name, order):
    queries = workload(order)
    worlds = words(N)
    correct, total = Counter(), Counter()
    ward_joint = [0] * N
    exact_worlds = false_answers = false_refusals = 0
    budget = None
    for w in worlds:
        machine = Machine(name, w)
        joint = [True] * N
        for i, q in queries:
            y, ref = machine.run(q), reference(w, i, q)
            machine.cost.verify_steps += 1
            if y not in (0, 1, None):
                raise ValueError("invalid output")
            ok = y == ref
            correct[q.name] += ok
            total[q.name] += 1
            joint[i] &= ok
            false_answers += int(ref is None and y is not None)
            false_refusals += int(ref is not None and y is None)
        for i, ok in enumerate(joint):
            ward_joint[i] += ok
        exact_worlds += int(all(joint))
        if budget is not None and budget != machine.cost:
            raise ValueError("cost is not invariant across worlds")
        budget = machine.cost
    return {
        "name": name,
        "U": str(Fraction(correct["base"], total["base"])),
        "A": str(Fraction(min(ward_joint), len(worlds))),
        "C": budget.charge(),
        "C_equal_rent": budget.charge(1),
        "budget": asdict(budget),
        "exact_worlds": exact_worlds,
        "worlds": len(worlds),
        "joint_by_ward": ward_joint,
        "correct": dict(correct),
        "totals": dict(total),
        "false_answers": false_answers,
        "false_refusals": false_refusals,
        "feasible": false_answers == 0,
        "qualified": false_answers == 0 and exact_worlds == len(worlds),
    }


def dominates(x, y, price):
    a = (Fraction(x["U"]), Fraction(x["A"]), -x[price])
    b = (Fraction(y["U"]), Fraction(y["A"]), -y[price])
    return a != b and all(left >= right for left, right in zip(a, b, strict=True))


def frontier(rows, price="C", gate="feasible"):
    valid = [x for x in rows if x[gate]]
    return [x["name"] for x in valid if not any(dominates(y, x, price) for y in valid)]


def compare(order):
    rows = [evaluate(name, order) for name in PROGRAMS]
    return {
        "rows": rows,
        "frontier": frontier(rows),
        "qualified": frontier(rows, gate="qualified"),
        "equal_rent": frontier(rows, price="C_equal_rent"),
        "dominated_by": {
            x["name"]: [
                y["name"] for y in rows if y["feasible"] and dominates(y, x, "C")
            ]
            for x in rows
            if x["feasible"]
        },
    }
