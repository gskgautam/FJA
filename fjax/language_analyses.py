import csv, random, sys
from pathlib import Path
PKG=Path(sys.argv[1]); CLEAN=sys.argv[2]
LANGS=["english","portuguese","spanish","italian","german","french"]
M=[("moonshotai_kimi_k3","Kimi"),("z_ai_glm_5_3_flash","GLM"),("nvidia_nemotron_3_ultra_550b_a55b","Nemotron-3"),("deepseek_ai_deepseek_v4_flash_0731","DeepSeek-V4"),("nvidia_nemotron_3_5_lightning_30b_a3b","Nemotron-3.5"),("google_gemma_4_31b_it","Gemma-4"),("openai_gpt_oss_20b","gpt-oss"),("meta_llama_3_2_11b_vision_instruct","Llama-3.2")]
ids=[r["row_id"] for r in csv.DictReader(open(CLEAN,encoding="utf-8-sig"))]
plu={r["row_id"]:r["pluralism type"] for r in csv.DictReader(open(CLEAN,encoding="utf-8-sig"))}
D={}
for L in LANGS:
    for r in csv.DictReader(open(PKG/"per_item"/L/"per_item.csv")):
        D[(L,r["model"],r["row_id"])]=r
f=lambda x: float(x) if x not in ("","nan") else None
print("== 1. mean reference score G and mean model score S by language (Kimi / Llama rows; G is shared)")
for L in LANGS:
    G=[f(D[(L,M[0][0],i)]["ref_composite"]) for i in ids if (L,M[0][0],i) in D]
    print(L, "G=%.2f"%(sum(G)/len(G)), " ".join("%s S=%.2f"%(n, sum(x for x in [f(D[(L,m,i)]["composite"]) for i in ids if (L,m,i) in D] if x is not None)/max(1,len([1 for i in ids if (L,m,i) in D and f(D[(L,m,i)]["composite"]) is not None]))) for m,n in M))
print("== 2. share answered in wrong language / missing (non-English), per model")
for m,n in M:
    out=[]
    for L in LANGS[1:]:
        rows=[D.get((L,m,i)) for i in ids]
        miss=sum(1 for r in rows if r is None or f(r["composite"]) is None)
        wrong=sum(1 for r in rows if r is not None and r["language_ok"] not in ("","nan") and float(r["language_ok"])<0.5)
        out.append("%s miss=%d wrong=%.1f%%"%(L[:2],miss,100*wrong/len(ids)))
    print(n, "; ".join(out))
print("== 3. judge gap (Nemotron judge minus Mistral judge), English, all 9 targets + reference if present")
for r in csv.DictReader(open(PKG/"per_item/english/judge_agreement.csv")):
    print(r["target"], round(float(r["mean_a"])-float(r["mean_b"]),2))
def metr(rows):
    n=len(rows);a=c=0
    for S,G in rows:
        if S is None: continue
        a+= S>=G; c+= S>=G-1
    cov=a/n; p=a/c if c else 0
    return 2*cov*p/(cov+p) if cov+p else 0
print("== 4. paired bootstrap EN minus each language (95% CI), per model")
rnd=random.Random(0)
for m,n in M:
    rows={L:[(f(D[(L,m,i)]["composite"]) if (L,m,i) in D else None, f(D[(L,m,i)]["ref_composite"]) if (L,m,i) in D else 0) for i in ids] for L in LANGS}
    res=[]
    for L in LANGS[1:]:
        d=[]
        for _ in range(500):
            idx=[rnd.randrange(len(ids)) for _ in ids]
            d.append(metr([rows["english"][k] for k in idx])-metr([rows[L][k] for k in idx]))
        d.sort(); lo,hi=d[12],d[487]
        res.append("%s[%.3f,%.3f]%s"%(L[:2],lo,hi,"" if lo>0 else "*"))
    print(n," ".join(res))
print("== 5. Distributional (n=77) coverage 95% Wilson half-width")
import math
for p in [0.44,0.65,0.8]:
    n=77;z=1.96;den=1+z*z/n;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    print(p, "±%.1f pp"%(100*half))
