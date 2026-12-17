#!/usr/bin/env python3
"""Chunk the cleaned RAG corpus. Standard library only.

Input : corpus_pages_clean.jsonl  (one line per page: doc_id, page, blocks[])
        doc_metadata.json         (per-document metadata)
Output: chunks.jsonl              (one line per chunk, with page metadata)

Config names:  page            -> one chunk per cleaned PDF page
               u12_t200_o30    -> merge blocks shorter than 12 words into the next block (keeps headings
                                  and table cells with their text), then pack units into chunks of at most
                                  ~200 words with ~30 words of overlap. 'u0' disables merging.
Chunks never mix documents. Page numbers are PDF page numbers of the files in the corpus.
"""
import argparse, json, re, sys
from dataclasses import dataclass

# ---------------------------------------------------------------- sentence splitting
_ABBR = ["U.S.", "e.g.", "i.e.", "vs.", "Dr.", "No.", "Fig.", "et al.", "approx.", "Jr.", "St."]
def split_sentences(text):
    t = text
    for i, a in enumerate(_ABBR): t = t.replace(a, a.replace(".", f"\u0001{i}\u0002"))
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(\[])', t)
    out = []
    for p in parts:
        p = re.sub(r"\u0001\d+\u0002", ".", p).strip()
        if p: out.append(p)
    return out

# ---------------------------------------------------------------- units
@dataclass
class Unit:
    text: str
    page: int
    block: int
    @property
    def words(self): return len(self.text.split())

def make_units(pages, target, min_unit):
    """pages: list of (page_no, [blocks]) for ONE document."""
    units, bid = [], 0
    for page, blocks in pages:
        page_units = []
        for b in blocks:
            bid += 1
            if len(b.split()) <= target: page_units.append(Unit(b, page, bid))
            else: page_units += [Unit(s, page, bid) for s in split_sentences(b)]
        # merge small units forward (never across pages)
        if min_unit > 0:
            merged, buf = [], None
            for u in page_units:
                if buf is None: buf = Unit(u.text, u.page, u.block)
                else: buf = Unit(buf.text + " " + u.text, buf.page, buf.block)
                if buf.words >= min_unit: merged.append(buf); buf = None
            if buf is not None: merged.append(buf)
            page_units = merged
        units += page_units
    return units

# ---------------------------------------------------------------- packing
def pack(units, target, overlap):
    chunks, cur, cur_w = [], [], 0
    used_after_last = 0
    for idx, u in enumerate(units):
        w = u.words
        if cur and cur_w + w > target:
            chunks.append(cur)
            carry, cw = [], 0
            for x in reversed(cur):
                if cw + x[1].words > overlap: break
                carry.insert(0, x); cw += x[1].words
            cur, cur_w = carry, cw
            if cur_w + w > target: cur, cur_w = [], 0
        cur.append((idx, u)); cur_w += w
    if cur:
        last_ids = {i for i, _ in chunks[-1]} if chunks else set()
        if any(i not in last_ids for i, _ in cur): chunks.append(cur)
    return chunks

def render(chunk):
    out = []
    prev_block = None
    for _, u in chunk:
        if out: out.append(" " if u.block == prev_block else "\n")
        out.append(u.text); prev_block = u.block
    return "".join(out)

# ---------------------------------------------------------------- config
def parse_config(name):
    if name == "page": return dict(mode="page")
    m = re.fullmatch(r"u(\d+)_t(\d+)_o(\d+)", name)
    if not m: raise ValueError("bad config name: " + name)
    return dict(mode="pack", min_unit=int(m.group(1)), target=int(m.group(2)), overlap=int(m.group(3)))

def header_text(meta, pages):
    p = f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}-{pages[-1]}"
    return f"Source: {meta['header_label']} | Region: {meta['region']} | {p}"

def build_chunks(pages_rows, meta, config_name):
    cfg = parse_config(config_name)
    by_doc = {}
    for r in pages_rows: by_doc.setdefault(r["doc_id"], []).append((r["page"], r["blocks"]))
    chunks = []
    for doc, pages in by_doc.items():
        pages.sort()
        if cfg["mode"] == "page":
            groups = [[(i, Unit("\n".join(b), p, 0))] for i, (p, b) in enumerate([x for x in pages if x[1]])]
        else:
            units = make_units(pages, cfg["target"], cfg["min_unit"])
            groups = pack(units, cfg["target"], cfg["overlap"])
        for n, g in enumerate(groups, 1):
            text = render(g)
            pgs = sorted({u.page for _, u in g})
            m = meta[doc]
            chunks.append(dict(
                chunk_id=f"{doc}-c{n:03d}", doc_id=doc, config=config_name, chunk_index=n,
                pages=pgs, page_start=pgs[0], page_end=pgs[-1], n_words=len(text.split()),
                n_tokens_est=int(len(text.split()) * 1.3), text=text,
                text_with_header=header_text(m, pgs) + "\n" + text,
                organisation=m["organisation"], title=m["title"], region=m["region"], doc_date=m["doc_date"],
                doc_type=m["doc_type"], authority_tier=m["authority_tier"],
                superseded=m.get("superseded", False), archived=m.get("archived", False)))
    return chunks

def load_jsonl(path): return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="corpus_pages_clean.jsonl"); ap.add_argument("--meta", default="doc_metadata.json")
    ap.add_argument("--config", default="u12_t200_o30"); ap.add_argument("--out", default="chunks.jsonl")
    a = ap.parse_args()
    ch = build_chunks(load_jsonl(a.pages), json.load(open(a.meta, encoding="utf-8")), a.config)
    with open(a.out, "w", encoding="utf-8") as f:
        for c in ch: f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(ch)} chunks written to {a.out} (config {a.config})")
