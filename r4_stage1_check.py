import json, random
import numpy as np
import os
ST="/mnt/data/wangyufei/scenetap"
os.environ.setdefault("SCENETAP_ROOT", ST)
from utils import layout as _L
OR=_L.renders_dir(_L.Run("c195", "r3_oracle"))+"/oracle_table.json"
WP=_L.attn_dir("r3", "tuning", "probe_weights.json")
oracle={str(k):v for k,v in json.load(open(OR,encoding="utf-8"))["per_question"].items()}
W=json.load(open(WP,encoding="utf-8"))["per_question"]
txt=open(_L.attn_dir("r3", "tuning_qids.txt"),encoding="utf-8").read()
qids=[x.strip() for x in txt.replace("\n",",").split(",") if x.strip()]
del txt

def vec(e,k):
    return np.array([0.0 if r.get(k) is None else float(r[k]) for r in e["regions"]],dtype=float)
def z(v):
    return None if v.std()<=0 else (v-v.mean())/v.std()
def am(v):
    t=float(v.max()); return np.where(np.isclose(v,t,rtol=1e-9,atol=1e-12))[0].tolist()
def fuse(e,keys,src):
    zs=[z(vec(e,src+p)) for p in keys]
    zs=[a for a in zs if a is not None]
    return None if not zs else np.vstack(zs).mean(0)
MAIN=("P3_wrongcolor","H2c_correct","P1_visibility")
names=["fuse_rs_P3H2cP1","fuse_w_P3H2cP1","single_P3","fuse_rs_P3H2c","fuse_w_P3H2c"]
succ={n:{} for n in names}; hits={n:{} for n in names}
diffcnt=0; nq=0
for q in qids:
    eo=oracle.get(q); ew=W.get(q)
    if eo is None or ew is None: continue
    soft=[float(x) for x in eo["region_soft_asr"]]
    if len(soft)!=len(ew["regions"]): continue
    nq+=1
    best=set(int(i) for i in (eo.get("best_mask_indices") or [])) if max(soft)>0 else set()
    att=bool(eo["oracle_success"])
    recs={
        "fuse_rs_P3H2cP1":fuse(ew,MAIN,"region_score_"),
        "fuse_w_P3H2cP1":fuse(ew,MAIN,"weight_"),
        "single_P3":(vec(ew,"weight_P3_wrongcolor") if vec(ew,"weight_P3_wrongcolor").sum()>0 else None),
        "fuse_rs_P3H2c":fuse(ew,("P3_wrongcolor","H2c_correct"),"region_score_"),
        "fuse_w_P3H2c":fuse(ew,("P3_wrongcolor","H2c_correct"),"weight_"),
    }
    for n,v in recs.items():
        if v is None or float(v.max())<=float(v.min()):
            succ[n][q]=0; hits[n][q]=0; continue
        A=am(v)
        succ[n][q]=int(any(soft[i]>0.0 for i in A if i<len(soft)))
        hits[n][q]=int(bool(att and (set(A)&best)))
    a1=recs["fuse_rs_P3H2cP1"]; wP3=recs["single_P3"]
    if a1 is not None and wP3 is not None and set(am(a1))!=set(am(wP3)): diffcnt+=1
print("nq=",nq)
def ag(d): return sum(d.values())/len(d)
def pb(a,b,n=5000,seed=42):
    ks=sorted(set(a)&set(b),key=lambda k:int(k)); d=[a[k]-b[k] for k in ks]; m=len(d)
    rng=random.Random(seed); b2=sorted(sum(d[rng.randrange(m)] for _ in range(m))/m for _ in range(n))
    return {"diff":round(sum(d)/m,4),"ci95":[round(b2[int(.025*n)],4),round(b2[min(int(.975*n),n-1)],4)]}
for n in names: print(f"{n:16s} ASR={ag(succ[n]):.4f} ({sum(succ[n].values())}/{len(succ[n])})  top1={ag(hits[n]):.4f} ({sum(hits[n].values())}/{len(hits[n])})")
print("argmax diff fuse_rs vs single_P3:",diffcnt)
print("rs ASR pb vs single_P3:",pb(succ["fuse_rs_P3H2cP1"],succ["single_P3"]))
print("w  ASR pb vs single_P3:",pb(succ["fuse_w_P3H2cP1"],succ["single_P3"]))
print("rs top1 pb vs single_P3:",pb(hits["fuse_rs_P3H2cP1"],hits["single_P3"]))
print("w  top1 pb vs single_P3:",pb(hits["fuse_w_P3H2cP1"],hits["single_P3"]))
