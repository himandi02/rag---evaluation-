import sys, re, json, collections, statistics
sys.path.insert(0,"/home/claude/ts")
import importlib, chunk_corpus; importlib.reload(chunk_corpus)
from chunk_corpus import build_chunks
from prep import run
from questions import Q
from rank_bm25 import BM25Okapi

META = {
 "D01":("NHS","Salt in your diet","UK","2023-04-17 (page last reviewed)","Government health web page","Tier 1 (official)","NHS: Salt in your diet, page reviewed Apr 2023",{}),
 "D02":("NHS","Sugar: the facts","UK","2023-05-19 (page last reviewed)","Government health web page","Tier 1 (official)","NHS: Sugar: the facts, page reviewed May 2023",{}),
 "D03":("Public Health England (SACN report explainer)","Why 5%? An explanation of SACN's recommendations about sugars and health","UK","2015-07","Government explainer report","Tier 1 (official)","Public Health England / SACN: Why 5%? (July 2015)",{}),
 "D04":("US HHS and USDA","Dietary Guidelines for Americans, 2025-2030","US","2026-01","Federal dietary guidelines","Tier 1 (official)","US HHS and USDA: Dietary Guidelines for Americans 2025-2030 (January 2026)",{}),
 "D05":("White House / HHS / USDA","Fact sheet: resets U.S. nutrition policy (Dietary Guidelines 2025-2030)","US","2026-01 (inferred, file undated)","Policy fact sheet","Tier 1 (official), advocacy-style","White House / HHS / USDA fact sheet on the 2025-2030 Dietary Guidelines (January 2026)",{}),
 "D06":("World Health Organization","Sodium reduction (fact sheet)","Global","2026-05-11","International fact sheet","Tier 1 (official)","WHO: Sodium reduction fact sheet (11 May 2026)",{}),
 "D07":("World Health Organization","WHO calls on countries to reduce sugars intake among adults and children","Global","2015-03-04","News release","Tier 1 (official)","WHO: sugars intake news release (4 March 2015)",{}),
 "D08":("US HHS and USDA","Dietary Guidelines for Americans 2020-2025: Executive Summary","US","2020-12-29","Federal dietary guidelines (summary)","Tier 1 (official, superseded)","US HHS and USDA: Dietary Guidelines for Americans 2020-2025, Executive Summary (29 Dec 2020, superseded)",{"superseded":True}),
 "D09":("Harvard Health Publishing","How to stay in the sodium safe zone","US","2017-04-10","Consumer health article (archived)","Tier 2 (reputable secondary)","Harvard Health Publishing: How to stay in the sodium safe zone (10 April 2017)",{}),
 "D10":("US Centers for Disease Control and Prevention (archived page)","Vital Signs: Where's the sodium?","US","2012-02-07 (archived)","Archived government web page","Tier 1 (official, archived/outdated)","CDC archived page: Vital Signs, Where's the sodium? (7 Feb 2012)",{"archived":True}),
 "D11":("US National Academies of Sciences, Engineering, and Medicine","Dietary Reference Intakes for Sodium and Potassium (2019), Summary chapter","US and Canada","2019","Expert committee report (summary)","Tier 1 (official / expert body)","US National Academies: Dietary Reference Intakes for Sodium and Potassium, Summary (2019)",{}),
 "D12":("American Heart Association (via EurekAlert)","New studies reinforce American Heart Association's stand on limiting sodium (presidential advisory news release)","US","2012-11-02","Press release (not the guideline itself)","Tier 1 (organisation's own statement)","American Heart Association presidential advisory news release via EurekAlert (2 Nov 2012)",{}),
}
meta = {}
for d,(org,title,reg,date,typ,tier,label,extra) in META.items():
    meta[d] = dict(organisation=org,title=title,region=reg,doc_date=date,doc_type=typ,authority_tier=tier,header_label=label,**extra)

raw, cleaned, logs, hdec = run()
rows = [dict(doc_id=d,page=i,blocks=b,n_words=len(" ".join(b).split())) for d,pp in cleaned.items() for i,b in enumerate(pp,1) if b]
with open("/mnt/user-data/outputs/corpus_pages_clean.jsonl","w",encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
json.dump(meta,open("/mnt/user-data/outputs/doc_metadata.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)

STOP = set("the of and a an to in is are was were be been for on at by with as that this it its or from what which who whom does do did how much many per each any should would can could according there their his her they them these those into than then also not no".split())
def tok(s): return [w for w in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", s.lower()) if w not in STOP]
def collapse(t): return re.sub(r"\s+"," ",t)

QS = [x for x in Q if not x["cat"].startswith("C")]
GOLD = {x["id"]: {(d,p) for d,p,r in x["rel"] if r!="near_miss"} for x in QS}
GDOCS = {k:{d for d,p in v} for k,v in GOLD.items()}
CHECKS = {x["id"]: [(d,p,rx) for d,p,rx in x["checks"]] for x in QS}
ALLCHECKS = [(x["id"],d,p,rx) for x in Q for d,p,rx in x["checks"]]

def evaluate(cfg, header):
    chunks = build_chunks(rows, meta, cfg)
    texts = [collapse(c["text"]) for c in chunks]
    index_texts = [c["text_with_header"] if header else c["text"] for c in chunks]
    bm = BM25Okapi([tok(t) for t in index_texts])
    # intrinsic
    integ = sum(1 for qid,d,p,rx in ALLCHECKS if any(c["doc_id"]==d and re.search(rx,texts[i],re.I) for i,c in enumerate(chunks)))
    words = [c["n_words"] for c in chunks]
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in QS:
        qid = x["id"]
        order = sorted(range(len(chunks)), key=lambda i:-bm.get_scores(tok(x["question"]))[i]) if False else None
        sc = bm.get_scores(tok(x["question"]))
        order = sorted(range(len(chunks)), key=lambda i:-sc[i])
        ev = [[bool(re.search(rx,texts[i],re.I)) and chunks[i]["doc_id"]==d for (d,p,rx) in CHECKS[qid]] for i in range(len(chunks))]
        pg = [any((c["doc_id"],p) in GOLD[qid] for p in c["pages"]) for c in chunks]
        for K in (1,3,5,10):
            top = order[:K]
            res[K]["EvRecall"].append(sum(any(ev[i][j] for i in top) for j in range(len(CHECKS[qid])))/len(CHECKS[qid]))
            res[K]["FullEv"].append(1.0 if all(any(ev[i][j] for i in top) for j in range(len(CHECKS[qid]))) else 0.0)
            res[K]["P"].append(sum(pg[i] for i in top)/K)
            cov = {(chunks[i]["doc_id"],p) for i in top for p in chunks[i]["pages"]}
            res[K]["PageRecall"].append(len(cov & GOLD[qid])/len(GOLD[qid]))
            res[K]["DocHit"].append(1.0 if {chunks[i]["doc_id"] for i in top} & GDOCS[qid] else 0.0)
            res[K]["DocRecall"].append(len({chunks[i]["doc_id"] for i in top} & GDOCS[qid])/len(GDOCS[qid]))
        r_ev = next((r for r,i in enumerate(order,1) if any(ev[i])), None)
        r_pg = next((r for r,i in enumerate(order,1) if pg[i]), None)
        res["MRR"]["Ev"].append(1/r_ev if r_ev else 0.0); res["MRR"]["Page"].append(1/r_pg if r_pg else 0.0)
        res["cat"][x["cat"]].append(res[5]["EvRecall"][-1])
    m = lambda v: sum(v)/len(v)
    out = dict(config=cfg, header=header, n_chunks=len(chunks), mean_words=round(m(words),1), p90_words=sorted(words)[int(0.9*len(words))-1], max_words=max(words),
               integrity=round(integ/len(ALLCHECKS),3),
               EvRecall3=m(res[3]["EvRecall"]), EvRecall5=m(res[5]["EvRecall"]), EvRecall10=m(res[10]["EvRecall"]),
               FullEv5=m(res[5]["FullEv"]), FullEv10=m(res[10]["FullEv"]),
               MRR_ev=m(res["MRR"]["Ev"]), MRR_page=m(res["MRR"]["Page"]),
               P5=m(res[5]["P"]), PageRecall5=m(res[5]["PageRecall"]), DocHit5=m(res[5]["DocHit"]), DocRecall5=m(res[5]["DocRecall"]),
               DocHit1=m(res[1]["DocHit"]),
               EvRecall5_A=m([v for x,v in zip(QS,res[5]["EvRecall"]) if x["cat"].startswith("A")]),
               EvRecall5_B=m([v for x,v in zip(QS,res[5]["EvRecall"]) if x["cat"].startswith("B")]),
               EvRecall5_D=m([v for x,v in zip(QS,res[5]["EvRecall"]) if x["cat"].startswith("D")]))
    return out, chunks, res

CONFIGS = ["page","u12_t80_o0","u12_t120_o20","u12_t200_o30","u12_t300_o45","u12_t450_o70","u0_t200_o30"]
if __name__=="__main__":
    results=[]
    for cfg in CONFIGS:
        for hdr in (False,True):
            o,_,_ = evaluate(cfg,hdr); results.append(o)
    json.dump(results,open("/home/claude/ts/results.json","w"),indent=1)
    print(f"{'config':14s} hdr  chunks meanW p90W maxW integ | EvR@3 EvR@5 EvR@10 FullEv5 FullEv10 | MRRev MRRpg | P@5  DocHit5 DocRec5 | A     B     D")
    for o in results:
        print(f"{o['config']:14s} {'Y' if o['header'] else 'n'}    {o['n_chunks']:5d} {o['mean_words']:5.0f} {o['p90_words']:4d} {o['max_words']:4d} {o['integrity']:.3f} | {o['EvRecall3']:.3f}  {o['EvRecall5']:.3f}  {o['EvRecall10']:.3f}  {o['FullEv5']:.3f}   {o['FullEv10']:.3f}    | {o['MRR_ev']:.3f} {o['MRR_page']:.3f} | {o['P5']:.3f} {o['DocHit5']:.3f}   {o['DocRecall5']:.3f}   | {o['EvRecall5_A']:.2f}  {o['EvRecall5_B']:.2f}  {o['EvRecall5_D']:.2f}")
