"""Extract + clean the 12 corpus PDFs into page-level blocks, with a removal log."""
import re, subprocess, json, collections
from corpus import FILES, UP

def norm_chars(t):
    t = re.sub(r"[\ue000-\uf8ff]", "", t)
    for a,b in [("\u2019","'"),("\u2018","'"),("\u201c",'"'),("\u201d",'"'),("\u2013","-"),("\u2014","-"),
                ("\u2010","-"),("\u2011","-"),("\u00a0"," "),("\u202b",""),("\u202c","")]:
        t = t.replace(a,b)
    return t

# ---------------- extraction ----------------
def pages_default(d):
    t = subprocess.run(["pdftotext",UP+FILES[d],"-"],capture_output=True,text=True).stdout
    return [p for p in t.split("\f")[:-1]]

BANNER_TOK = {"This","site","uses","cookies.","For","more","information","on","cookies","visit:"}
def pages_d11():
    """NASEM print: remove the fixed cookie banner by coordinates, rebuild lines from words."""
    subprocess.run(["pdftotext","-bbox",UP+FILES["D11"],"/tmp/d11_bbox.html"],check=True)
    html = open("/tmp/d11_bbox.html",encoding="utf-8").read()
    wre = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>')
    out = []
    for pg in html.split("<page ")[1:]:
        W = [(float(a),float(b),float(c),float(d_),t) for a,b,c,d_,t in wre.findall(pg)]
        keep = []
        for x0,y0,x1,y1,t in W:
            if 673 <= y0 <= 678 and x0 <= 331 and (t in BANNER_TOK or set(t) == {"_"}): continue
            if 687 <= y0 <= 691 and t.startswith("https://www.nationalacademies.org/legal"): continue
            keep.append((x0,y0,x1,y1,t))
        keep.sort(key=lambda w:(round(w[1]/3),w[0]))
        # group into lines by y proximity
        lines, cur, cury = [], [], None
        for w in keep:
            if cury is None or abs(w[1]-cury) <= 3: cur.append(w); cury = w[1] if cury is None else cury
            else: lines.append(cur); cur=[w]; cury=w[1]
        if cur: lines.append(cur)
        txtlines = [(l[0][1], " ".join(w[4] for w in sorted(l,key=lambda w:w[0]))) for l in lines]
        # paragraph breaks: gap clearly larger than the typical line gap
        gaps = [b[0]-a[0] for a,b in zip(txtlines,txtlines[1:]) if 0 < b[0]-a[0] < 40]
        med = sorted(gaps)[len(gaps)//2] if gaps else 20
        page, prev = [], None
        for y,t in txtlines:
            if prev is not None and y-prev > med*1.35: page.append("")
            page.append(t); prev = y
        out.append("\n".join(page))
    return out

# ---------------- per-document cleaning rules ----------------
TS = re.compile(r"^\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2} [AP]M$")
PAGECTR = re.compile(r"^\d+/\d+$")
RULES = {
 # (line_regexes_to_drop, drop_first_title_line_after_timestamp)
 "D01": dict(lines=[TS, PAGECTR, re.compile(r"^https://www\.nhs\.uk/"), re.compile(r"^Salt in your diet - NHS$")]),
 "D02": dict(lines=[TS, PAGECTR, re.compile(r"^https://www\.nhs\.uk/"), re.compile(r"^Sugar: the facts - NHS$")]),
 "D03": dict(lines=[re.compile(r"^Why 5%\? An explanation of SACN.s recommendations about sugars and health$"), re.compile(r"^\d{1,2}$")]),
 "D04": dict(lines=[re.compile(r"^Dietary Guidelines for Americans, 2025.2030 \| \d+$")]),
 "D05": dict(lines=[re.compile(r"^[•]$")]),
 "D06": dict(lines=[TS, PAGECTR, re.compile(r"^https://www\.who\.int/"), re.compile(r"^Donate$"), re.compile(r"^©$"),
                    re.compile(r"^(العربية|中文|Français|Русский|Español)$")]),
 "D07": dict(lines=[TS, PAGECTR, re.compile(r"^https://www\.who\.int/"), re.compile(r"^Donate$"), re.compile(r"^©$"),
                    re.compile(r"^(العربية|中文|Français|Русский|Español)$")]),
 "D08": dict(lines=[re.compile(r"^Page \d+ \| Dietary Guidelines for Americans, 2020-2025 \| Executive Summary$"),
                    re.compile(r"^Dietary Guidelines for Americans, 2020-2025 \| Executive Summary \| Page \d+$")]),
 "D09": dict(lines=[re.compile(r"^Harvard Health Publishing · How to stay in the sodium safe zone$"), re.compile(r"^Page \d of 3$"),
                    re.compile(r"^Original Source: Harvard Health Publishing")]),
 "D10": dict(lines=[re.compile(r"^View in CDC Archive$"), re.compile(r"^Go to CDC Archive Home Page$")]),
 "D11": dict(lines=[re.compile(r"^Get this book$"), re.compile(r"^Visit NAP\.edu/10766"), re.compile(r"^<< Previous Chapter"),
                    re.compile(r"^This page intentionally left blank\.$")]),
 "D12": dict(lines=[re.compile(r"^Media Contact$"), re.compile(r"^Alexandra Paterson$"), re.compile(r"@heart\.org$"), re.compile(r"^Office: ")]),
}
INLINE = {
 "D01": [(re.compile(r"\s*\(Link: [^)]*\)"), "")], "D02": [(re.compile(r"\s*\(Link: [^)]*\)"), "")],
}
# page-level cuts: drop from the first block containing `start` up to (not incl.) first block matching `until` (or page end)
CUTS = {
 ("D01",3): dict(start=r"^More in Food types", until=None),
 ("D02",6): dict(start=r"^More in Food types", until=r"^Sugar: the facts$"),
 ("D11",22): dict(start=r"^Next Chapter: Part I", until=None),
}
DROP_PAGES = {("D11",23): "site navigation / footer", ("D12",3): "blank page"}
D11_HEAD = [re.compile(r"^Dietary Reference Intakes for Sodium and$"), re.compile(r"^Potassium \(2019\)$"), re.compile(r"^Chapter: Summary$")]

def clean_pages(d, raw):
    log = collections.Counter(); out = []
    rules = RULES[d]["lines"] + (D11_HEAD if d=="D11" else [])
    for i, text in enumerate(raw, 1):
        if (d,i) in DROP_PAGES:
            log["page dropped: "+DROP_PAGES[(d,i)]] += 1; out.append([]); continue
        lines = [norm_chars(l).strip() for l in text.split("\n")]
        kept = []
        for l in lines:
            if l and any(r.search(l) for r in rules):
                log["line removed"] += 1; continue
            kept.append(l)
        # blocks by blank lines
        blocks, cur = [], []
        for l in kept:
            if l == "":
                if cur: blocks.append(" ".join(cur)); cur = []
            else: cur.append(l)
        if cur: blocks.append(" ".join(cur))
        for rx, rep in INLINE.get(d, []):
            nb = []
            for b in blocks:
                b2 = rx.sub(rep, b)
                if b2 != b: log["inline link text removed"] += 1
                nb.append(b2)
            blocks = nb
        cut = CUTS.get((d,i))
        if cut:
            s = next((k for k,b in enumerate(blocks) if re.search(cut["start"], b)), None)
            if s is not None:
                e = len(blocks)
                if cut["until"]:
                    e = next((k for k,b in enumerate(blocks) if k > s and re.search(cut["until"], b)), len(blocks))
                log["navigation blocks removed"] += e - s
                blocks = blocks[:s] + blocks[e:]
        blocks = [re.sub(r"\s+"," ",b).strip() for b in blocks]
        blocks = [b for b in blocks if b and not re.fullmatch(r"[•+\-]", b)]
        n0 = len(blocks)
        blocks = [b for b in blocks if not re.fullmatch(r"(\d\s*)?(https?://\S+\s*)+", b)]
        if len(blocks) != n0: log["URL-only blocks removed"] += n0 - len(blocks)
        out.append(blocks)
    return out, log

def build_vocab(all_blocks):
    plain, hyph = collections.Counter(), collections.Counter()
    for d, pages in all_blocks.items():
        for blocks in pages:
            for b in blocks:
                for tok in re.findall(r"[A-Za-z][A-Za-z\-]*[A-Za-z]", b):
                    (hyph if "-" in tok else plain)[tok.lower()] += 1
    return plain, hyph

KEEP_PREFIX = {"non","of","self","cross","well","high","low","long","short","dose","risk","intake","all","least","meta"}

def fix_hyphen_breaks(all_blocks):
    """Join words split by line-end hyphens (e.g. 'impli- cated'); decide using the corpus vocabulary."""
    plain, hyph = build_vocab(all_blocks)
    decisions = []
    pat = re.compile(r"([A-Za-z]{2,})- ([a-z]{2,})")
    for d, pages in all_blocks.items():
        for pi, blocks in enumerate(pages, 1):
            for bi, b in enumerate(blocks):
                def rep(m):
                    a, c = m.group(1), m.group(2)
                    joined, hy = (a+c).lower(), (a+"-"+c).lower()
                    if a.lower() in KEEP_PREFIX: choice, out = "keep hyphen (compound prefix)", f"{a}-{c}"
                    elif hyph[hy] > 0 and plain[joined] == 0: choice, out = "keep hyphen", f"{a}-{c}"
                    elif plain[joined] > 0: choice, out = "join", a+c
                    elif hyph[hy] > 0: choice, out = "keep hyphen", f"{a}-{c}"
                    else: choice, out = "join (not in vocabulary)", a+c
                    decisions.append((d, pi, m.group(0), out, choice))
                    return out
                nb = pat.sub(rep, b)
                if nb != b: pages[pi-1][bi] = nb
    return decisions

def run():
    raw = {d: (pages_d11() if d=="D11" else pages_default(d)) for d in FILES}
    cleaned, logs = {}, {}
    for d in FILES:
        cleaned[d], logs[d] = clean_pages(d, raw[d])
    decisions = fix_hyphen_breaks({"D11": cleaned["D11"]}) if True else []
    return raw, cleaned, logs, decisions
