#!/usr/bin/env python3
"""Native Init/Lean-only factoring pilot; no GRH build or model API."""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import time

HERE=pathlib.Path(__file__).resolve().parent
WIDTHS=(8,32,128)
VARIANTS=("inline","factored")
REPEATS=3

def conjunction(es):
    return " ∧ ".join(["("+e+")" for e in es]+["True"])

def term(es):
    x="True.intro"
    for e in reversed(es):x="And.intro ("+e+") ("+x+")"
    return x

def source(family,width,variant):
    if family=="seesaw":
        # Fixed c, then per-twist Ψ, then every column.
        eqs=[f"(psi + col + {j}) = ((col + (c + twist)) + {j})" for j in range(width)]
        prop="∃ c : Nat, 0 < c ∧ ∀ twist : Nat, ∃ psi : Nat, psi = c + twist ∧ ∀ col : Nat, "+conjunction(eqs)
        intro=["refine ⟨1, by decide, ?_⟩","intro twist","refine ⟨1 + twist, rfl, ?_⟩","intro col"]
        es=[f"congrArg (fun n : Nat => n + {j}) (Nat.add_comm (1 + twist) col)" for j in range(width)]
    elif family=="index":
        # Common l and S represented by stride s, then all twists and columns.
        # Explicit divisibility witnesses use the very same selected stride.
        eqs=[f"∃ k : Nat, (s * col) * ({j}+1) + s * twist = s * k" for j in range(width)]
        prop="∃ l : Nat, l ≤ 1 ∧ ∃ s : Nat, s = 2 ^ l ∧ ∀ twist col : Nat, "+conjunction(eqs)
        intro=["refine ⟨1, by decide, 2, by decide, ?_⟩","intro twist col"]
        es=[f"⟨col * ({j}+1) + twist, ((congrArg (fun x : Nat => x + 2 * twist) (Nat.mul_assoc 2 col ({j}+1))).trans (Nat.mul_add 2 (col * ({j}+1)) twist).symm)⟩" for j in range(width)]
    else:raise ValueError(family)
    proof="  "+"\n  ".join(intro)+"\n"
    if variant=="factored":proof+="  as_aux_lemma =>\n    exact "+term(es)+"\n"
    else:proof+="  exact "+term(es)+"\n"
    return "import Lean\nset_option maxRecDepth 4096\nset_option maxHeartbeats 8000000\nnamespace GRHCFixture\n\ndef Spec : Prop := "+prop+"\n\ntheorem root : Spec := by\n"+proof+"end GRHCFixture\n"

def run(args,cwd,env,timeout=120):
    p=subprocess.run(args,cwd=cwd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{args} failed {p.returncode}:\n{p.stdout[-12000:]}")
    return p.stdout

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=pathlib.Path)
    parser.add_argument("--work",type=pathlib.Path,required=True)
    a=parser.parse_args()
    out=a.output.resolve();work=a.work.resolve()
    work.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    lean=shutil.which("lean")
    if not lean:raise RuntimeError("Lean required")
    version=run([lean,"--version"],work,env)
    prefix=pathlib.Path(run([lean,"--print-prefix"],work,env).strip())
    checker=str(prefix/"bin"/"leanchecker")
    if not pathlib.Path(checker).is_file():raise RuntimeError("leanchecker missing from pinned toolchain")
    if "version 4.35.0" not in version:raise RuntimeError("toolchain mismatch")
    rows=[]
    # Native negative control: weakening uniform witnesses changes the proposition.
    run([lean,str(HERE/"GRHCUniformControls.lean")],work,env)
    for family in ("seesaw","index"):
        for width in WIDTHS:
            pair={}
            for variant in VARIANTS:
                folder=work/family/str(width)/variant
                folder.mkdir(parents=True)
                code=source(family,width,variant);(folder/"Fixture.lean").write_text(code)
                pair[variant]=(folder,code)
            # Same exact statement, same proof after the declared factoring edit.
            if pair["inline"][1].replace("  exact And.intro","  as_aux_lemma =>\n    exact And.intro",1)!=pair["factored"][1]:
                raise RuntimeError("unexpected transformation")
            times={v:[] for v in VARIANTS}
            for rep in range(REPEATS):
                for variant in (VARIANTS if rep%2==0 else VARIANTS[::-1]):
                    folder,code=pair[variant]
                    o=folder/"Fixture.olean";o.unlink(missing_ok=True)
                    log=folder/"time.txt"
                    run(["/usr/bin/time","-f","%e %M","-o",str(log),lean,"-o","Fixture.olean","Fixture.lean"],folder,env)
                    sec,rss=log.read_text().split()
                    times[variant].append({"seconds":float(sec),"peak_rss_kib":int(rss)})
            for variant in VARIANTS:
                folder,code=pair[variant]
                local={**env,"LEAN_PATH":str(folder)}
                # Kernel replay is a separate gate; probe overhead excluded from compile metrics.
                replay=run([checker,"Fixture"],folder,local)
                probe=run([lean,str(HERE/"GRHCFixtureProbe.lean")],folder,local)
                recs=[json.loads(l.split("\t",1)[1]) for l in probe.splitlines() if l.startswith("GRHC_FIXTURE\t")]
                if len(recs)!=1:raise RuntimeError("missing/duplicate native receipt "+probe[-8000:])
                axiom_lines=[line for line in probe.splitlines() if line.startswith("'GRHCFixture.root' ")]
                if len(axiom_lines)!=1:
                    raise RuntimeError("missing or ambiguous root axiom report "+probe[-8000:])
                if axiom_lines[0]=="'GRHCFixture.root' does not depend on any axioms":
                    axioms=[]
                else:
                    match=re.fullmatch(r"'GRHCFixture.root' depends on axioms: \[(.*?)\]",axiom_lines[0])
                    if not match:raise RuntimeError("unexpected axiom format "+probe[-8000:])
                    axioms=sorted(x.strip() for x in match.group(1).split(",") if x.strip())
                if not set(axioms)<={"propext"}:
                    raise RuntimeError("unexpected axiom budget "+repr(axioms))
                if variant=="inline":
                    baseline_axioms=axioms
                elif axioms!=baseline_axioms:
                    raise RuntimeError("factoring changed exact baseline axiom set")
                rows.append({"family":family,"width":width,"variant":variant,
                    "source_sha256":hashlib.sha256(code.encode()).hexdigest(),
                    "olean_bytes":(folder/"Fixture.olean").stat().st_size,
                    "kernel_replay":"passed","axioms":axioms,"measurement":recs[0],
                    "compile_trials":times[variant],
                    "median_seconds":statistics.median(r["seconds"] for r in times[variant]),
                    "median_peak_rss_kib":statistics.median(r["peak_rss_kib"] for r in times[variant])})
    out.write_text(json.dumps({"schema":"grhc-native-factoring-v1","lean":version.strip(),
        "uniformity_controls":"passed","rows":rows,"scope":"synthetic Lean fixtures, compilation RSS/time; kernel replay separate; not GRH proof replay"},indent=2)+"\n")

if __name__=="__main__":main()
