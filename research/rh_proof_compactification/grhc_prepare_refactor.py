#!/usr/bin/env python3
"""Prepare source-locked, independent auxiliary-lemma variants. Never edit upstream."""
import argparse
import difflib
import hashlib
import pathlib
import subprocess

PIN = "72fead102f663d5c7a407964a13dc0cf9d977207"
SEESAW = "grh-compact/src/New/Seesaw/SeesawTheorem.lean"
INDEX = "grh-compact/src/New/Columns/LocalStatement.lean"
BLOBS = {SEESAW:"0e6f5541f15ddb75c30751d22163bfdbd4194d91",INDEX:"9d5bd0d698b0db2850cbd306d8d400d7e99a3547"}

def blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()

def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError("expected exactly one source-locked anchor")
    return s.replace(old,new,1)

def variants(s,i):
    # The first target begins after construction of the common c and each Ψ.
    # Keep the existing tactic script intact inside an auxiliary lemma.
    start="  · simp; congr; apply s₂ _ b\n"
    end="  simpa [inner_smul_right] using! G _ ⟨_, Ξ.2.conj⟩"
    if s.count(start)!=1 or s.count(end)!=1:
        raise ValueError("seesaw anchors")
    p=s.index(start); q=s.index(end,p)
    first=s[p:q]
    # Only wrap the first already-solved Prop goal. The other goal stays intact.
    a="  ·\n    as_aux_lemma =>\n      "+first[4:].split("\n",1)[0]+"\n"
    a+="".join("  "+line if line.strip() else line for line in first.splitlines(keepends=True)[1:])
    x=once(s,first,a)
    # Second goal is a separate candidate, not combined in the initial comparison.
    tail=s[q:]
    if tail.count("\nlemma ") or tail.count("\ntheorem "):
        raise ValueError("unexpected seesaw suffix")
    y=once(s,tail,"  as_aux_lemma =>\n"+"".join("  "+line if line.strip() else line for line in tail.splitlines(keepends=True)))
    old=(":= ⟨⟨⟩, fun g ↦ by\n"
         "    erw [weylGauge_smul]; grw [h g, e] <;> simp [norm_p_eq_inv, rpow_neg, NeZero.one_le, NeZero.ne]⟩")
    new=(":= by\n"
         "    as_aux_lemma =>\n"
         "      exact ⟨⟨⟩, fun g ↦ by\n"
         "        erw [weylGauge_smul]; grw [h g, e] <;> simp [norm_p_eq_inv, rpow_neg, NeZero.one_le, NeZero.ne]⟩")
    z=once(i,old,new)
    # The source statement and quantifier nesting are outside all edited spans.
    return {"seesaw-invariance":(SEESAW,s,x),"seesaw-equality":(SEESAW,s,y),"index-gauge":(INDEX,i,z)}

def prepare(root,out):
    git=lambda *a: subprocess.check_output(["git","-C",str(root),*a],text=True).strip()
    if git("rev-parse","HEAD")!=PIN or git("status","--porcelain","--untracked-files=no"):
        raise ValueError("pinned clean tracked checkout required")
    texts={}
    for p,h in BLOBS.items():
        data=(root/p).read_bytes()
        if blob(data)!=h: raise ValueError("source blob mismatch: "+p)
        texts[p]=data.decode("utf-8")
    out.mkdir(parents=True,exist_ok=False)
    for key,(p,before,after) in variants(texts[SEESAW],texts[INDEX]).items():
        if before==after: raise ValueError("empty candidate")
        patch="".join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
            fromfile="a/"+p,tofile="b/"+p))
        dst=out/(key+".patch"); dst.write_text(patch,encoding="utf-8")
        subprocess.run(["git","-C",str(root),"apply","--check",str(dst.resolve())],check=True)
        print(key,blob(after.encode()),len(patch),"patch bytes")
    if git("status","--porcelain","--untracked-files=no"):
        raise ValueError("source changed during preparation")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkout",type=pathlib.Path)
    p.add_argument("output",type=pathlib.Path)
    a=p.parse_args();prepare(a.checkout.resolve(),a.output.resolve())
