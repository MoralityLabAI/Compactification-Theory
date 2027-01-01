#!/usr/bin/env python3
"""RH-COMP-06: exact live-interface schedules and fixed-order retention."""
import collections
import functools
import hashlib
import heapq
import json
import pathlib
import random
import sys
import zipfile
from rh_comp_08_12 import interval_dual, verify_interval_certificate

PINS = {
    "readable": (15272592206, "bb5e29bbbf1487e53eaecb74a111cf5d5b70bafe88f1440a52ed13d30731af32"),
    "compact": (15273311206, "8cb340df84c96cbfb331a71982903e42ade863565beadb1354d1f32e5c164971"),
}
HERE = pathlib.Path(__file__).resolve().parent

def name(parts):
    return ".".join(str(x[1]) for x in parts)

def refs(r,k):
    return {a["id"] for a in r[k]["constants"] + r[k]["projection_types"]}

def union(xs):
    return set().union(*xs)

def read(e,p):
    p=pathlib.Path(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==PINS[e][1]
    with zipfile.ZipFile(p) as z:
        assert z.namelist()==[e+".json"]
        assert z.infolist()[0].file_size<=32*1024**2
        d=json.loads(z.read(e+".json"))
    m=json.loads((HERE/"grhc_native_manifest.json").read_text())
    targets=json.loads((HERE/"grhc_targeted_roots.json").read_text())
    pin=m["external_exports"][e]
    assert d["input"]["bytes"]==pin["bytes_uncompressed"]
    assert d["input"]["sha256"]==pin["sha256_uncompressed"]
    assert d["root_names"]==list(dict.fromkeys(m["config"][e]["roots"]+targets[e]))
    assert d["status"]=="hash_pinned_export_inspection"
    return d

def schedule(d):
    rows=d["rows"]; names={r["id"]:name(r["name"]) for r in rows}; ids=set(names)
    assert len(ids)==len(rows)==len(d["root_names"])
    assert len(ids)<=18 and not d["missing_roots"] and not d["summary"]["missing_declarations"]
    assert d["limits"]["hard_cap"]["cap"]<=6*1024**3 and d["limits"]["hard_cap"]["swap"]==0
    assert all(r["kind"]=="thm" and r["depth"]==0 and not r["structural_links"] and not refs(r,"recursor_rules") for r in rows)
    f={r["id"]:refs(r,"type")|refs(r,"value") for r in rows}
    body={r["id"]:refs(r,"value") for r in rows}
    first=set(d["root_ids"][:len(d["first_hop_roots"])])
    old=union(f[i] for i in first)-first
    boundary=union(f.values())-ids
    assert boundary==set(d["summary"]["boundary"])
    assert set(d["root_names"])==set(names.values()) and len(old&ids)==11
    assert d["summary"]["expression_visits"]==sum(r["type"]["expression_nodes"]+r["value"]["expression_nodes"] for r in rows)
    keys=sorted(ids,key=names.get); n=len(keys); full=(1<<n)-1
    rootidx={k:i for i,k in enumerate(keys)}
    extidx={k:i for i,k in enumerate(sorted(boundary))}
    deps=[sum(1<<rootidx[j] for j in f[k]&ids) for k in keys]
    ext=[sum(1<<extidx[j] for j in f[k]-ids) for k in keys]
    @functools.lru_cache(None)
    def unions(s):
        if not s:return 0,0
        bit=s&-s; i=bit.bit_length()-1; a,b=unions(s^bit)
        return a|deps[i],b|ext[i]
    @functools.lru_cache(None)
    def frontier(s):
        _,old=unions(s); want,more=unions(full^s)
        return s&want,old&more
    def ready(s):
        return [i for i in range(n) if not s>>i&1 and deps[i]&s==deps[i]]
    def cost(s,i):
        l,r=frontier(s)
        assert deps[i]&l==deps[i]
        return l.bit_count()+(r|ext[i]).bit_count()+1
    def replay(order):
        s=0; peak=0
        for i in order:
            assert i in ready(s)
            peak=max(peak,cost(s,i)); s|=1<<i
        assert s==full
        return peak
    dp={0:(0,-1)}; trans=0
    for s in range(full+1):
        if s not in dp:continue
        for i in ready(s):
            trans+=1; t=s|1<<i; c=max(dp[s][0],cost(s,i))
            if t not in dp or c<dp[t][0]:dp[t]=(c,i)
    s=full; order=[]
    while s:
        i=dp[s][1]; order.append(i); s^=1<<i
    order.reverse(); opt=replay(order)
    assert opt==dp[full][0]
    @functools.lru_cache(None)
    def backward(s):
        if s==full:return 0
        done={k for i,k in enumerate(keys) if s>>i&1}; pending=ids-done
        seen=union(f[k]-ids for k in done); future=union(f[k] for k in pending)
        live=(seen|done)&future; best=None
        for k in sorted(pending):
            if f[k]&ids<=done:
                alloc=len(live|(f[k]-ids))+1
                val=max(alloc,backward(s|1<<rootidx[k]))
                best=val if best is None else min(best,val)
        assert best is not None
        return best
    assert backward(0)==opt
    lb=max(len(f[k])+1 for k in keys)
    # Retain completed internal sinks to the end; external handle semantics
    # remain identical to the original RH-COMP-06 replay.
    sinkmask=full ^ functools.reduce(int.__or__, deps, 0)
    def retention_cost(s,i):
        return cost(s,i)+(s&sinkmask).bit_count()
    @functools.lru_cache(None)
    def retention_opt(s):
        if s==full:return 0
        return min(max(retention_cost(s,i),retention_opt(s|1<<i)) for i in ready(s))
    opt_ret=retention_opt(0)
    assert opt<=opt_ret<=opt+sinkmask.bit_count()
    @functools.lru_cache(None)
    def common(s):
        if s==full:return ()
        for i in ready(s):
            if cost(s,i)<=opt and retention_cost(s,i)<=opt_ret:
                tail=common(s|1<<i)
                if tail is not None:return (i,)+tail
        return None
    common_order=common(0)
    ret_order=[]; s=0
    while s!=full:
        i=min(ready(s),key=lambda i:(max(retention_cost(s,i),retention_opt(s|1<<i)),i))
        ret_order.append(i);s|=1<<i
    def retained_peak(o):
        s=0;p=0
        for i in o:
            assert i in ready(s)
            p=max(p,retention_cost(s,i));s|=1<<i
        assert s==full
        return p
    assert retained_peak(ret_order)==opt_ret
    if common_order is not None:
        assert replay(common_order)==opt and retained_peak(common_order)==opt_ret
    first_excess=None;s=0
    external_ids=sorted(boundary)
    for step,i in enumerate(order):
        p=cost(s,i)
        if first_excess is None and p>lb:
            l,r=frontier(s)
            first_excess={"step":step,"allocated":names[keys[i]],"peak_at_step":p,
                "internal_live":[names[keys[j]] for j in range(n) if l>>j&1],
                "external_handles":[j for k,j in enumerate(external_ids) if (r|ext[i])>>k&1]}
        s|=1<<i
    assert (first_excess is None)==(opt==lb)
    def policy(kind,seed=0):
        s=0; out=[]; rng=random.Random(seed)
        while s!=full:
            r=ready(s)
            i=(min(r,key=lambda i:(cost(s,i),sum(x.bit_count() for x in frontier(s|1<<i)),i)) if kind=="greedy" else rng.choice(r) if kind=="random" else r[0])
            out.append(i); s|=1<<i
        return replay(out)
    samples=sorted(policy("random",i) for i in range(256))
    return {
        "roots":n,"expression_visits":d["summary"]["expression_visits"],
        "body_visits":sum(r["value"]["expression_nodes"] for r in rows),
        "boundary":len(boundary),"old_boundary":len(old),
        "resolved_old_boundary":len(old&ids),"new_boundary":len(boundary-old),
        "internal_edges":sum(len(v&ids) for v in f.values()),
        "root_table":[{"name":names[r["id"]],"type_nodes":r["type"]["expression_nodes"],
            "body_nodes":r["value"]["expression_nodes"],"unique_refs":len(f[r["id"]]),
            "internal_body_refs":sorted(names[i] for i in body[r["id"]]&ids),
            "internal_type_refs":sorted(names[i] for i in refs(r,"type")&ids)} for r in rows],
        "schedule":{"reachable_ideals":len(dp),"transitions":trans,"local_lb":lb,
            "optimal_peak":opt,"star_gap":opt-lb,"first_star_excess":first_excess,
            "retention_optimal_peak":opt_ret,"retention_star_gap":opt_ret-lb,
            "sink_convention_penalty":opt_ret-opt,"common_optimal_order":None if common_order is None else [names[keys[i]] for i in common_order],
            "retention_optimal_order":[names[keys[i]] for i in ret_order],
            "lexical_peak":policy("lexical"),"greedy_peak":policy("greedy"),
            "random_256_min":samples[0],"random_256_median":(samples[127]+samples[128])/2,
            "random_256_max":samples[-1],"optimal_order":[names[keys[i]] for i in order]},
    }

def select_intervals(intervals,capacity):
    starts=collections.defaultdict(list); ends=collections.defaultdict(list)
    for i,(a,b) in enumerate(intervals):
        assert 0<=a<=b<len(capacity)
        starts[a].append((b,i)); ends[b+1].append(i)
    active=set(); kept=set(); h=[]
    for t,c in enumerate(capacity):
        assert c>=0
        for i in ends[t]:active.discard(i)
        for b,i in starts[t]:
            active.add(i); kept.add(i); heapq.heappush(h,(-b,-i))
        while len(active)>c:
            while -h[0][1] not in active:heapq.heappop(h)
            _,neg=heapq.heappop(h); i=-neg; active.remove(i); kept.remove(i)
    assert all(sum(a<=t<=b for i,(a,b) in enumerate(intervals) if i in kept)<=c for t,c in enumerate(capacity))
    return kept

def test():
    rng=random.Random(271828); checks=0
    for trial in range(2048):
        n=rng.randrange(1,8); cap=[rng.randrange(0,4) for _ in range(n)]
        k=rng.randrange(0,10); rs=[]
        for i in range(k):
            a=rng.randrange(n); rs.append((a,rng.randrange(a,n)))
        x=select_intervals(rs,cap); best=0
        for s in range(1<<k):
            if s.bit_count()<=best:continue
            if all(sum(a<=t<=b for i,(a,b) in enumerate(rs) if s>>i&1)<=c for t,c in enumerate(cap)):
                best=s.bit_count()
        assert len(x)==best
        assert verify_interval_certificate(rs,cap,x,interval_dual(rs,cap))
        checks+=1
    return checks

def evaluate(d,order,cap):
    names={name(r["name"]):r for r in d["rows"]}
    ids={r["id"] for r in d["rows"]}
    f={k:refs(r,"type")|refs(r,"value") for k,r in names.items()}
    ext=[f[k]-ids for k in order]; deps=[f[k]&ids for k in order]
    done=set(); live_counts=[]; mandatory=[]
    for t,k in enumerate(order):
        assert deps[t]<=done
        live=done&union(deps[t:]); live_counts.append(len(live))
        mandatory.append(len(live)+len(ext[t])+1); done.add(names[k]["id"])
    if max(mandatory)>cap:return {"feasible":False,"mandatory_peak":max(mandatory)}
    slots=[cap-m for m in mandatory]; positions=collections.defaultdict(list)
    for t,es in enumerate(ext):
        for i in sorted(es):positions[i].append(t)
    gaps=[]; keys=[]; adjacent=0; total=sum(map(len,ext))
    for i,ps in sorted(positions.items()):
        for a,b in zip(ps,ps[1:]):
            if b==a+1:adjacent+=1
            else:gaps.append((a+1,b-1)); keys.append((i,a,b))
    keep=select_intervals(gaps,slots); loads=total-adjacent-len(keep)
    dual=interval_dual(gaps,slots)
    assert verify_interval_certificate(gaps,slots,keep,dual)
    last=set(); replayed=0; peak=0; kept_gap={keys[i] for i in keep}
    for t,es in enumerate(ext):
        retained=set()
        for i,ps in positions.items():
            for a,b in zip(ps,ps[1:]):
                if a<t<=b and (b==a+1 or (i,a,b) in kept_gap):
                    retained.add(i); break
        assert retained<=last
        now=retained|es; replayed+=len(es-retained)
        peak=max(peak,len(now)+live_counts[t]+1); last=now
    assert replayed==loads and peak<=cap
    return {"feasible":True,"mandatory_peak":max(mandatory),"peak":peak,"loads":loads,
        "minimum_possible_loads":len(positions),"reloads":loads-len(positions),
        "uncached_loads":total,"retained_nontrivial_gaps":len(keep),
        "total_nontrivial_gaps":len(gaps),"adjacent_reuses":adjacent,
        "retention_certificate":{"capacity":slots,"intervals":gaps,"selected":sorted(keep),"dual":dual}}

def main():
    if len(sys.argv)!=3:
        raise SystemExit("usage: python grhc_expanded_schedule.py READABLE.zip COMPACT.zip")
    out={"schema":"grhc-expanded-schedule-v2","ci_run":46168881266,
        "interval_oracle_trials":test(),"results":{}}
    for e,p in zip(PINS,sys.argv[1:]):
        d=read(e,p); v=schedule(d); s=v["schedule"]
        lb,opt=s["local_lb"],s["optimal_peak"]
        caps=sorted(set([lb,(lb+opt)//2,opt]))
        v["fixed_order_retention"]={str(c):evaluate(d,s["optimal_order"],c) for c in caps}
        v["artifact_id"],v["zip_sha256"]=PINS[e]
        out["results"][e]=v
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
