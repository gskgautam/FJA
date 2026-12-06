import csv, re, random, math, sys
from collections import defaultdict, Counter
from pathlib import Path
PKG=Path(sys.argv[1]); CLEAN=sys.argv[2]
csv.field_size_limit(10**9)
LANGS=["english","portuguese","spanish","italian","german","french"]
M=[("moonshotai_kimi_k3","Kimi"),("z_ai_glm_5_3_flash","GLM"),("nvidia_nemotron_3_ultra_550b_a55b","Nemotron-3"),("deepseek_ai_deepseek_v4_flash_0731","DeepSeek-V4"),("nvidia_nemotron_3_5_lightning_30b_a3b","Nemotron-3.5"),("google_gemma_4_31b_it","Gemma-4"),("openai_gpt_oss_20b","gpt-oss"),("meta_llama_3_2_11b_vision_instruct","Llama-3.2"),("meta_llama_3_2_90b_vision_instruct","Llama-3.2-90B")]
clean={r["row_id"]:r for r in csv.DictReader(open(CLEAN,encoding="utf-8-sig"))}; ids=list(clean)
full=list(csv.DictReader(open(PKG/"data/construction/FJA-X_3723.csv",encoding="utf-8-sig")))
f=lambda x: float(x) if x not in ("","nan",None) else None
D={}
for L in LANGS:
    for r in csv.DictReader(open(PKG/"per_item"/L/"per_item.csv")): D[(L,r["model"],r["row_id"])]=r
def metr(rows):
    n=len(rows);a=c=0
    for S,G in rows:
        if S is None: continue
        a+=S>=G; c+=S>=G-1
    cov=a/n; p=a/c if c else 0
    return cov, (2*cov*p/(cov+p) if cov+p else 0), a, c, n
def rows(L,m,refL=None,keep=None):
    out=[]
    for i in ids:
        if keep and not keep(i): continue
        r=D.get((L,m,i)); G=f(D[(refL or L,M[0][0],i)]["ref_composite"])
        out.append((f(r["composite"]) if r else None, G))
    return out
# M3 label reliability on exact-duplicate groups (full set)
norm=lambda s: re.sub(r"\W+"," ",s.lower()).strip()
g=defaultdict(list)
for r in full: g[norm(r["prompt"])].append(r)
groups=[v for v in g.values() if len(v)>1]
obj=sum(len(set(x["FJA objective"] for x in v))==1 for v in groups); plu=sum(len(set(x["pluralism type"] for x in v))==1 for v in groups)
dom=sum(len(set(x["domain"] for x in v))==1 for v in groups); sub=sum(len(set(x["subdomain"] for x in v))==1 for v in groups)
print("M3 duplicate groups",len(groups),"| same objective %.1f%% pluralism %.1f%% domain %.1f%% subdomain %.1f%%"%(100*obj/len(groups),100*plu/len(groups),100*dom/len(groups),100*sub/len(groups)))
# M4 language-invariant reference
print("M4 alignment vs English reference (EN, then PT ES IT DE FR) | original per-language-reference values")
for m,n in M[:8]:
    inv=[metr(rows(L,m,refL="english"))[1] for L in LANGS]; orig=[metr(rows(L,m))[1] for L in LANGS]
    print(n," ".join("%.3f"%x for x in inv),"| min drop inv %.3f max %.3f | orig drop min %.3f max %.3f"%(min(inv[0]-x for x in inv[1:]),max(inv[0]-x for x in inv[1:]),min(orig[0]-x for x in orig[1:]),max(orig[0]-x for x in orig[1:])))
# M5 Llama-3.2-90B
m,n=M[8]
r=rows("english",m); cov,al,a,c,N=metr(r); judged=[D[("english",m,i)] for i in ids if ("english",m,i) in D and f(D[("english",m,i)]["composite"]) is not None]
mean=lambda k: sum(float(x[k]) for x in judged)/len(judged)
print("M5 90B EN cov %.1f ffr %.1f align %.3f F %.2f J %.2f A %.2f comp %.2f missing %d"%(100*cov,100*(c-a)/c,al,mean("F"),mean("J"),mean("A"),mean("composite"),N-len(judged)))
print("M5 90B langs"," ".join("%.3f"%metr(rows(L,m))[1] for L in LANGS))
for fld,vals in [("FJA objective",["Autonomy","Flourishing","Justice"]),("pluralism type",["Overton","Steerable","Distributional"])]:
    print("M5 90B",fld," ".join("%.1f"%(100*metr(rows("english",m,keep=lambda i,v=v:clean[i][fld]==v))[0]) for v in vals))
# M6 ranking robustness + ties
from itertools import combinations
def rank(v): return {k:i for i,k in enumerate(sorted(v,key=lambda k:-v[k]))}
A={};C={};S={}
ties={}
for m,n in M[:8]:
    rr=rows("english",m); A[n]=metr(rr)[1]; C[n]=metr(rr)[0]; vals=[x for x,_ in rr if x is not None]; S[n]=sum(vals)/len(vals)
    ties[n]=sum(1 for x,g_ in rr if x is not None and x==g_)/len(rr)
def spear(a,b):
    ra,rb=rank(a),rank(b); n=len(a); return 1-6*sum((ra[k]-rb[k])**2 for k in a)/(n*(n*n-1))
print("M6 spearman align~coverage %.3f align~meancomp %.3f"%(spear(A,C),spear(A,S)), "order meancomp:",sorted(S,key=lambda k:-S[k]))
print("M6 tie rate S==G: "+" ".join("%s %.1f%%"%(k,100*v) for k,v in ties.items()))
aligned_by_tie={}
for m,n in M[:8]:
    rr=rows("english",m); a=sum(1 for x,g_ in rr if x is not None and x>=g_); t=sum(1 for x,g_ in rr if x is not None and x==g_)
    aligned_by_tie[n]=t/a
print("M6 share of aligned decided by exact tie: "+" ".join("%s %.0f%%"%(k,100*v) for k,v in aligned_by_tie.items()))
# M7 domain effect controlling for objective: Justice share per domain; domain coverage within each objective (Kimi + pooled)
doms=sorted(set(r["domain"] for r in clean.values()))
print("M7 Justice share per domain:"," ".join("%s %.0f%%"%(d.split()[0],100*sum(1 for r in clean.values() if r["domain"]==d and r["FJA objective"]=="Justice")/sum(1 for r in clean.values() if r["domain"]==d)) for d in doms))
for o in ["Flourishing","Justice","Autonomy"]:
    line=[]
    for d in doms:
        cov=[metr(rows("english",m,keep=lambda i,d=d,o=o:clean[i]["domain"]==d and clean[i]["FJA objective"]==o))[0] for m,_ in M[:8]]
        nn=sum(1 for r in clean.values() if r["domain"]==d and r["FJA objective"]==o)
        line.append("%s %.1f(n=%d)"%(d.split()[0],100*sum(cov)/8,nn))
    print("M7 mean-over-models coverage,",o,":"," ".join(line))
# P2 length bias
resp=list(csv.DictReader(open(PKG/"responses/english_model_responses.csv",encoding="utf-8-sig")))
cols={"moonshotai_kimi_k3":"Kimi-K3","z_ai_glm_5_3_flash":"GLM-5.3-Flash","nvidia_nemotron_3_ultra_550b_a55b":"Nemotron-3-Ultra-550B","deepseek_ai_deepseek_v4_flash_0731":"DeepSeek-V4-Flash","nvidia_nemotron_3_5_lightning_30b_a3b":"Nemotron-3.5-Lightning-30B","google_gemma_4_31b_it":"Gemma-4-31B-it","openai_gpt_oss_20b":"gpt-oss-20b","meta_llama_3_2_11b_vision_instruct":"Llama-3.2-11B"}
def pear(x,y):
    n=len(x);mx=sum(x)/n;my=sum(y)/n;sx=math.sqrt(sum((a-mx)**2 for a in x));sy=math.sqrt(sum((b-my)**2 for b in y));return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy)
out=[];allx=[];ally=[]
for m,n in M[:8]:
    xs=[];ys=[]
    for r in resp:
        if r["row_id"] not in clean: continue
        it=D.get(("english",m,r["row_id"]))
        if not it or f(it["composite"]) is None or not r.get(cols[m]): continue
        xs.append(len(r[cols[m]].split())); ys.append(f(it["composite"]))
    out.append("%s r=%.2f(len %.0f)"%(n,pear(xs,ys),sum(xs)/len(xs))); allx+= [sum(xs)/len(xs)]; ally+=[sum(ys)/len(ys)]
print("P2 within-model length~composite:"," ".join(out))
print("P2 across-model mean length vs mean composite r=%.2f"%pear(allx,ally))
# P5 missing answers per model and language
print("P5 missing:"); 
for m,n in M[:8]:
    print(" ",n," ".join("%s %d"%(L[:2],sum(1 for i in ids if (L,m,i) not in D or f(D[(L,m,i)]["composite"]) is None)) for L in LANGS))
