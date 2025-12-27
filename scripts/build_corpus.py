import re, json, hashlib, math, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from pdfminer.high_level import extract_text
from transformers import AutoTokenizer

MIN_SECTION_BODY_CHARS = 150 

DEFAULT_INPUT_FILES = [
    "/Users/whitesungun/Desktop/GazeRAG/data/external/1.pdf",
    "/Users/whitesungun/Desktop/GazeRAG/data/external/2.pdf",
    "/Users/whitesungun/Desktop/GazeRAG/data/external/3.pdf",
    "/Users/whitesungun/Desktop/GazeRAG/data/external/4.pdf",
    "/Users/whitesungun/Desktop/GazeRAG/data/external/5.pdf",
]
DEFAULT_OUT_JSONL = Path("/Users/whitesungun/Desktop/GazeRAG/data/processed/corpus_chunks.jsonl")
DEFAULT_OUT_CSV   = Path("/Users/whitesungun/Desktop/GazeRAG/data/processed/corpus_chunks.csv")

TOKENIZER_NAME = "intfloat/e5-small-v2"
MAX_TOKENS     = 780
TARGET_P90     = (150, 200)
OVERLAP        = 0.15
SUMMARY_SENT   = (2, 4)
META_MAX_CHARS = 200

AFFILIATION_PAT = re.compile(
    r"(\b(university|hospital|centre|school|institute|trust|department|unit|nihr|lab)\b)|(\b(uk|usa|australia|germany)\b)",
    flags=re.I,
)

# ===== Text Preprocessing & Segmentation Functions =====

def basic_clean(text: str) -> str:
    text = re.sub(r"(\b[a-zA-Z0-9]\b\s+){10,}", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\n?Page \d+(\s+of\s+\d+)?\s*\n", "\n", text, flags=re.I)
    text = re.sub(r"\n?\d+\s*/\s*\d+\n", "\n", text)
    text = re.sub(r"\n?©.*?\n", "\n", text)
    text = re.sub(r"\n?All rights reserved.*?\n", "\n", text, flags=re.I)
    text = re.sub(r"\n?https?://\S+\n", "\n", text)
    text = re.sub(r"\n?www\.\S+\n", "\n", text)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    text = re.sub(r"^[\s\-–—_=]{3,}$", "", text, flags=re.M)
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_pages_greedy(raw_text: str):
    pages = re.split(r"\n\s*\n(?=\S)", raw_text)
    merged, buf = [], []
    for p in pages:
        if len(p.strip()) < 50 and buf:
            buf.append(p)
        else:
            if buf:
                merged.append("\n\n".join(buf)); buf = []
            merged.append(p)
    if buf:
        merged.append("\n\n".join(buf))
    return merged

def remove_repeated_headers_footers(pages):
    def head2(x): return "\n".join(x.strip().splitlines()[:2]).strip()
    def tail2(x): return "\n".join(x.strip().splitlines()[-2:]).strip()
    heads, tails = {}, {}
    for p in pages:
        if not p.strip(): continue
        heads[head2(p)] = heads.get(head2(p), 0) + 1
        tails[tail2(p)] = tails.get(tail2(p), 0) + 1
    rmh = {k for k, v in heads.items() if v >= 3 and k}
    rmt = {k for k, v in tails.items() if v >= 3 and k}
    cleaned = []
    for p in pages:
        lines = p.splitlines()
        if lines and "\n".join(lines[:2]).strip() in rmh: lines = lines[2:]
        if lines and "\n".join(lines[-2:]).strip() in rmt: lines = lines[:-2]
        cleaned.append("\n".join(lines))
    return cleaned

_HDR_PAT = re.compile(
    r"^((\d+(\.\d+)*)\s+.+|[A-Z][A-Z0-9 \-,:/()]{6,}|"
    r"(introduction|background|methods?|results?|discussion|conclusion|summary|guideline|table|figure).*)$",
    flags=re.I
)

def detect_sections(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sections = []
    cur_title, cur_buf = "Preamble", []
    for ln in lines:
        if _HDR_PAT.match(ln) and len(ln.split()) <= 20:
            if cur_buf:
                sections.append((cur_title, "\n".join(cur_buf).strip()))
                cur_buf = []
            cur_title = re.sub(r"\s+", " ", ln).strip()
        else:
            cur_buf.append(ln)
    if cur_buf:
        sections.append((cur_title, "\n".join(cur_buf).strip()))
    return sections

_SENT_PAT = re.compile(r"(?<!\b[A-Z])[.?!]\s+(?=[A-Z(])")

def sentence_split(text: str):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    sents = []
    for para in paras:
        parts = re.split(_SENT_PAT, para)
        sents.extend([p.strip() for p in parts if p.strip()])
    return sents

_STOP = set("""
a an the and or of to in on for with without within from by as at that this these those is are was were be being been have has had do does did can could should would may might will shall
we you he she they it them his her their our your not no yes if then else than into over under about across among per via etc
""".split())

def simple_extractive_summary(text: str, sent_range=SUMMARY_SENT):
    sents = sentence_split(text)
    if not sents: return ""
    tf = {}
    for s in sents:
        for w in re.findall(r"[A-Za-z]+", s):
            lw = w.lower()
            if lw in _STOP or len(lw) <= 2: continue
            tf[lw] = tf.get(lw, 0) + 1
    scores = []
    for i, s in enumerate(sents):
        sc = 0
        for w in re.findall(r"[A-Za-z]+", s):
            lw = w.lower()
            if lw in _STOP or len(lw) <= 2: continue
            sc += tf.get(lw, 0)
        sc = sc * (1.0 + 0.15 * (1.0 - i / max(1, len(sents)-1)))
        scores.append((sc, i, s))
    scores.sort(reverse=True, key=lambda x: (x[0], -x[1]))
    k = max(sent_range[0], min(sent_range[1], math.ceil(len(sents) * 0.1)))
    top = sorted(scores[:k], key=lambda x: x[1])
    return " ".join([t[2] for t in top]).strip()

def infer_year(text: str) -> str:
    head = text[:2000]
    m = re.findall(r"(19|20)\d{2}", head)
    if not m: return ""
    years = [int(x) for x in re.findall(r"(?:19|20)\d{2}", head)]
    return str(max(years)) if years else ""

def make_meta_line(source: str, year: str, section: str, extra: dict = None) -> str:
    parts = [f"source: {source}"]
    if year: parts.append(f"year: {year}")
    if section: parts.append(f"section: {section}")
    if extra:
        for k, v in extra.items():
            if v: parts.append(f"{k}: {v}")
    line = "[ " + " | ".join(parts) + " ]"
    return line[:META_MAX_CHARS]

def hash_id(prefix: str, text: str) -> str:
    h = hashlib.md5((prefix + text[:200]).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}__{h}"

# ===== Token-related Functions =====

class TokenSizer:
    def __init__(self, model_name=TOKENIZER_NAME):
        try:
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.ok = True
        except Exception:
            self.tok = None
            self.ok = False
            print(f"[WARN] AutoTokenizer '{model_name}' failed to load, falling back to word count approximation.")

    def count(self, txt: str) -> int:
        if self.ok:
            return len(self.tok.encode(txt, add_special_tokens=False))
        return int(len(txt.split()) * 1.3)

    def chunk(self, sentences, max_tokens=MAX_TOKENS, overlap_ratio=OVERLAP):
        chunks, cur, cur_tok = [], [], 0
        ov = int(max_tokens * overlap_ratio)
        for s in sentences:
            t = self.count(s)
            if t >= max_tokens:
                if cur:
                    chunks.append(" ".join(cur)); cur, cur_tok = [], 0
                chunks.append(" ".join(s.split()[:max_tokens]))
                continue
            if cur_tok + t <= max_tokens:
                cur.append(s); cur_tok += t
            else:
                if cur: chunks.append(" ".join(cur))
                back, acc = [], 0
                for ss in reversed(cur):
                    acc += self.count(ss); back.append(ss)
                    if acc >= ov: break
                cur = list(reversed(back)) + [s]
                cur_tok = sum(self.count(ss) for ss in cur)
        if cur: chunks.append(" ".join(cur))
        return chunks

# ===== Processing a Single PDF =====

def process_pdf(pdf_path: Path, tok: TokenSizer) -> list:
    raw = extract_text(str(pdf_path)) or ""
    raw_clean = basic_clean(raw)
    pages = remove_repeated_headers_footers(split_pages_greedy(raw_clean))
    doc_text = "\n\n".join(pages)

    year = infer_year(doc_text)
    sections = detect_sections(doc_text)

    final_sections = []
    for i, (title, body) in enumerate(sections):
        if title == "Preamble" and len(body.strip()) < 100:
            if re.search(r"(use only|reprint|copyright|contact)", body, re.I):
                print(f"[FILTER] Skipping short Preamble copyright: {pdf_path.name}")
                continue

        if len(body.strip()) < MIN_SECTION_BODY_CHARS and "Preamble" not in title:
            continue

        is_affiliation_like = AFFILIATION_PAT.search(title) is not None and len(body.strip()) < 500

        if is_affiliation_like and final_sections:
            last_title, last_body = final_sections.pop()
            new_body = f"{last_body}\n\n[AFFILIATION METADATA: {body.strip()}]"
            final_sections.append((last_title, new_body))
            print(f"[MERGE] Merged Affiliation '{title}' into section: {last_title}")
            continue

        final_sections.append((title, body))

    lens = [len(p) for p in pages]
    cum  = np.cumsum([0] + lens)

    rows = []

    LOW_VALUE_SECTION_PAT = re.compile(
        r"^(references|bibliography|acknowledgements|appendices|supplementary|contributions?|author contributions?|conflicts?)$",
        flags=re.I,
    )
    METADATA_KEYWORDS = ["doi", "pmid", "rights and permissions", "published by", "to cite", "orcid"]

    for title, body in final_sections:
        if LOW_VALUE_SECTION_PAT.search(title):
            print(f"[FILTER] Skipping low-value section: {title}")
            continue

        if not body.strip():
            continue

        is_metadata_title = any(kw in title.lower() for kw in ["thorax", "published"])
        is_metadata_content = any(kw in body.lower() for kw in METADATA_KEYWORDS)

        if len(body.strip()) < 500 and (is_metadata_title or is_metadata_content):
            print(f"[FILTER] Skipping suspected metadata section: {title}")
            continue

        sentences = sentence_split(body)
        if not sentences:
            continue
        chunks = tok.chunk(sentences, MAX_TOKENS, OVERLAP)

        pos = 0
        for ch in chunks:
            L = len(ch)
            start = pos
            end   = pos + L
            pos   = end
            ps = int(np.searchsorted(cum, start, side="right") - 1)
            pe = int(np.searchsorted(cum, end,   side="right") - 1)
            ps = max(0, min(ps, len(pages)-1)) if pages else 0
            pe = max(0, min(pe, len(pages)-1)) if pages else 0

            meta_line = make_meta_line(pdf_path.name, year, title)
            content_with_meta = f"passage: {meta_line}\n{ch.strip()}"

            cid = hash_id(pdf_path.stem, ch)
            rows.append({
                "chunk_id": cid,
                "chunk_type": "content",
                "text_content": content_with_meta,
                "source": pdf_path.name,
                "section": title,
                "year": year,
                "page_start": int(ps + 1),
                "page_end": int(pe + 1),
                "chars": len(content_with_meta),
                "tokens_e5": tok.count(content_with_meta),
            })

        summary = simple_extractive_summary(body, SUMMARY_SENT)
        if summary:
            meta_line = make_meta_line(pdf_path.name, year, title, {"chunk": "summary"})
            summary_text = f"passage: {meta_line}\n{summary}"
            sid = hash_id(pdf_path.stem + "_summary", summary)
            rows.append({
                "chunk_id": sid,
                "chunk_type": "summary",
                "text_content": summary_text,
                "source": pdf_path.name,
                "section": title,
                "year": year,
                "page_start": None,
                "page_end": None,
                "chars": len(summary_text),
                "tokens_e5": tok.count(summary_text),
            })

    return rows

def parse_args():
    parser = argparse.ArgumentParser(description="Build corpus chunks from PDF files.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=DEFAULT_INPUT_FILES,
        help="List of input PDF files. If not provided, uses the hard-coded defaults in the script."
    )
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=DEFAULT_OUT_JSONL,
        help="Output JSONL path for chunks."
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help="Output CSV path for chunks."
    )
    parser.add_argument(
        "--tokenizer-name",
        type=str,
        default=TOKENIZER_NAME,
        help="HF tokenizer name for token counting (default: intfloat/e5-small-v2)."
    )
    return parser.parse_args()

def main():
    args = parse_args()

    tok = TokenSizer(args.tokenizer_name)
    all_rows = []

    print("Starting sequential PDF processing...")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    for f in tqdm(args.inputs, desc="Processing PDFs"):
        pdf_path = Path(f)
        if not pdf_path.exists():
            print(f"[WARN] Missing or inaccessible local file (path not found in environment): {pdf_path}")
            continue
        try:
            rows = process_pdf(pdf_path, tok)
            all_rows.extend(rows)
        except Exception as e:
            print(f"[ERROR] {pdf_path.name}: {e}")

    if not all_rows:
        df = pd.DataFrame(columns=[
            "chunk_id", "chunk_type", "text_content", "source", "section", "year",
            "page_start", "page_end", "chars", "tokens_e5"
        ])
    else:
        df = pd.DataFrame(all_rows)

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df.to_csv(args.out_csv, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
