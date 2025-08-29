"""
Semantic Search Pipeline for PDFs/Markdown/HTML using SentenceTransformers + FAISS.

Features
- Robust text extraction (pdfminer.six + PyPDF2 fallback, HTML boilerplate removal, MD cleanup)
- Normalization (Unicode NFKC, HTML entities, line/whitespace cleanup, soft hyphen fixes)
- Sentence-aware chunking with overlap
- Exact-duplicate chunk filtering
- Embedding with all-mpnet-base-v2 (normalized vectors)
- FAISS IndexFlatIP (cosine via normalized vectors)
- Search with metadata mapping back to file + chunk
- Save/Load index + metadata for reuse

Optional
- OCR fallback for scanned PDFs (requires pdf2image + pytesseract). Disabled by default.

Usage
------
from SemanticSearchPipeline import SemanticSearchPipeline

pipe = SemanticSearchPipeline(folder_path="./docs")
pipe.build_corpus()          # extract + preprocess + chunk + dedup
pipe.build_index()           # embed + faiss index

results = pipe.search("zero-knowledge proofs in payments", top_k=5)
for r in results:
    print(r["score"], r["path"], r["chunk_id"], r["text"][:120])

pipe.save("./index")        # writes ./index.faiss and ./index.meta.json

# Later/session reload
pipe2 = SemanticSearchPipeline()
pipe2.load("./index")
results = pipe2.search("zero-knowledge", top_k=5)

"""
from __future__ import annotations
import os
import re
import glob
import json
import time
import html
import unicodedata
import hashlib
from typing import List, Dict, Tuple, Optional

# External deps: bs4, sentence-transformers, faiss-cpu, pdfminer.six, PyPDF2
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# ----------------------- Normalization -----------------------

def normalize_text(text: str) -> str:
    if not text:
        return ""
    # Unicode + HTML entities
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)

    # Newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove soft hyphen and fix hyphenated line breaks
    text = text.replace("\u00AD", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Single newlines inside paragraphs -> space; keep double \n as paragraph
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Collapse whitespace and excess blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

# ----------------------- Extractors -----------------------

def extract_text_from_pdf(path: str) -> str:
    """Try pdfminer.six first, then PyPDF2. Returns normalized text."""
    text = ""
    # pdfminer.six
    try:
        from pdfminer.high_level import extract_text as pdfminer_extract
        text = pdfminer_extract(path) or ""
    except Exception:
        text = ""
    # PyPDF2 fallback
    if not text:
        try:
            import PyPDF2
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                pages = []
                for page in reader.pages:
                    t = page.extract_text() or ""
                    pages.append(t)
                text = "\n\n".join(pages)
        except Exception:
            text = ""
    return normalize_text(text)


def extract_text_from_md(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Remove heading markers, inline links, code ticks
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`{1,3}(.*?)`{1,3}", r"\1", text, flags=re.DOTALL)
    return normalize_text(text)


def extract_text_from_html(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    # Remove boilerplate
    for tag in soup(["script", "style", "noscript", "template", "header", "footer", "nav", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return normalize_text(text)


def ocr_pdf_if_needed(path: str) -> Optional[str]:
    """Optional OCR (disabled by default in pipeline). Requires pdf2image + pytesseract.
    Returns normalized OCR text or None on failure.
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract
        images = convert_from_path(path)
        ocr_texts = [pytesseract.image_to_string(img) for img in images]
        return normalize_text("\n\n".join(ocr_texts))
    except Exception:
        return None

# ----------------------- Chunking -----------------------

def split_into_sentences(text: str) -> List[str]:
    # Simple sentence splitter (avoid heavy deps). Works reasonably for DE/EN.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ0-9])", text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(text: str, max_chars: int = 1600, overlap_chars: int = 200) -> List[str]:
    sents = split_into_sentences(text)
    chunks: List[str] = []
    cur = ""
    for s in sents:
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
                cur = (cur[-overlap_chars:] + " " + s).strip()
            else:
                # extremely long single sentence, hard cut
                chunks.append(s[:max_chars])
                cur = s[max_chars - overlap_chars:]
    if cur:
        chunks.append(cur)
    return chunks

# ----------------------- Dedup -----------------------

def dedup_exact(strings: List[str]) -> Tuple[List[str], List[int]]:
    seen, out, idx_map = set(), [], []
    for i, s in enumerate(strings):
        h = hashlib.md5(s.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(s)
            idx_map.append(i)
    return out, idx_map

# ----------------------- Pipeline -----------------------

class SemanticSearchPipeline:
    def __init__(
        self,
        folder_path: Optional[str] = None,
        patterns: Optional[List[Tuple[str, str]]] = None,
        use_ocr: bool = False,
        max_chars: int = 1600,
        overlap_chars: int = 200,
        model_name: str = "all-mpnet-base-v2",
    ) -> None:
        """
        patterns: list of (glob_pattern, type), types in {"pdf","md","html"}
        """
        self.folder_path = folder_path
        self.use_ocr = use_ocr
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None

        self.paths: List[str] = []
        self.texts: List[str] = []
        self.metas: List[Dict] = []

        self.chunks: List[str] = []
        self.chunk_meta: List[Dict] = []
        self.embs: Optional[np.ndarray] = None
        self.index: Optional[faiss.IndexFlatIP] = None

        self.patterns = patterns or [
            ("**/*.pdf", "pdf"),
            ("**/*.md", "md"),
            ("**/*.html", "html"),
        ]

    # --------- Loading & Preprocessing ---------
    def _extract(self, path: str, typ: str) -> str:
        if typ == "pdf":
            txt = extract_text_from_pdf(path)
            if not txt and self.use_ocr:
                ocr = ocr_pdf_if_needed(path)
                if ocr:
                    txt = ocr
            return txt
        elif typ == "md":
            return extract_text_from_md(path)
        elif typ == "html":
            return extract_text_from_html(path)
        else:
            raise ValueError(f"Unsupported type: {typ}")

    def build_corpus(self) -> None:
        if not self.folder_path:
            raise ValueError("folder_path is not set")
        paths: List[str] = []
        texts: List[str] = []
        metas: List[Dict] = []
        for pattern, typ in self.patterns:
            for p in glob.glob(os.path.join(self.folder_path, pattern), recursive=True):
                abspath = os.path.abspath(p)
                try:
                    txt = self._extract(abspath, typ)
                    if not txt:
                        continue
                    paths.append(abspath)
                    texts.append(txt)
                    metas.append({
                        "path": abspath,
                        "ext": os.path.splitext(abspath)[1].lower(),
                        "size": os.path.getsize(abspath) if os.path.exists(abspath) else None,
                        "mtime": int(os.path.getmtime(abspath)) if os.path.exists(abspath) else None,
                    })
                except Exception as e:
                    print(f"Fehler bei {abspath}: {e}")
        self.paths, self.texts, self.metas = paths, texts, metas

        # Chunk & dedup
        all_chunks, meta = [], []
        for doc_id, (p, t, m) in enumerate(zip(self.paths, self.texts, self.metas)):
            chunks = chunk_text(t, max_chars=self.max_chars, overlap_chars=self.overlap_chars)
            for j, c in enumerate(chunks):
                all_chunks.append(c)
                meta.append({"doc_id": doc_id, "chunk_id": j, "path": p, "mtime": m.get("mtime")})
        all_chunks_dedup, keep = dedup_exact(all_chunks)
        self.chunks = all_chunks_dedup
        self.chunk_meta = [meta[i] for i in keep]

    # --------- Embedding & Index ---------
    def _ensure_model(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build_index(self) -> None:
        if not self.chunks:
            raise ValueError("No chunks available. Call build_corpus() first.")
        self._ensure_model()
        embs = self.model.encode(self.chunks, convert_to_numpy=True, normalize_embeddings=True)
        self.embs = embs.astype("float32")
        dim = self.embs.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embs)

    # --------- Search ---------
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.index is None:
            raise ValueError("Index not built. Call build_index().")
        self._ensure_model()
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        D, I = self.index.search(q, top_k)
        results = []
        for rank, (idx, score) in enumerate(zip(I[0], D[0])):
            if idx == -1:
                continue
            meta = self.chunk_meta[idx]
            results.append({
                "rank": rank + 1,
                "score": float(score),
                "path": meta["path"],
                "doc_id": meta["doc_id"],
                "chunk_id": meta["chunk_id"],
                "text": self.chunks[idx],
            })
        return results

    # --------- Persistence ---------
    def save(self, out_prefix: str) -> None:
        if self.index is None or self.embs is None:
            raise ValueError("Nothing to save. Build index first.")
        faiss.write_index(self.index, f"{out_prefix}.faiss")
        payload = {
            "model_name": self.model_name,
            "max_chars": self.max_chars,
            "overlap_chars": self.overlap_chars,
            "paths": self.paths,
            "metas": self.metas,
            "chunks": self.chunks,
            "chunk_meta": self.chunk_meta,
        }
        with open(f"{out_prefix}.meta.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def load(self, out_prefix: str) -> None:
        index_path = f"{out_prefix}.faiss"
        meta_path = f"{out_prefix}.meta.json"
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("Index or metadata file not found.")
        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.model_name = payload.get("model_name", self.model_name)
        self.max_chars = payload.get("max_chars", self.max_chars)
        self.overlap_chars = payload.get("overlap_chars", self.overlap_chars)
        self.paths = payload.get("paths", [])
        self.metas = payload.get("metas", [])
        self.chunks = payload.get("chunks", [])
        self.chunk_meta = payload.get("chunk_meta", [])
        # Embeddings are stored implicitly inside the FAISS index; no need to reload "embs".

    # --------- Utilities ---------
    def doc_summary(self) -> List[Dict]:
        """Quick overview of loaded docs and chunk counts."""
        by_doc = {}
        for m in self.chunk_meta:
            by_doc.setdefault(m["path"], 0)
            by_doc[m["path"]] += 1
        out = []
        for p in sorted(by_doc):
            size = None
            mtime = None
            for meta in self.metas:
                if meta.get("path") == p:
                    size = meta.get("size")
                    mtime = meta.get("mtime")
                    break
            out.append({"path": p, "chunks": by_doc[p], "size": size, "mtime": mtime})
        return out

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Semantic Search Pipeline")
    parser.add_argument("folder", help="Folder with documents")
    parser.add_argument("--index-prefix", default="./index", help="Output prefix for index files")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR fallback for PDFs")
    parser.add_argument("--query", default=None, help="Run a query after building the index")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    pipe = SemanticSearchPipeline(folder_path=args.folder, use_ocr=args.ocr)
    print("[1/3] Building corpus...")
    pipe.build_corpus()
    print(f"  Loaded {len(pipe.paths)} docs -> {len(pipe.chunks)} chunks")

    print("[2/3] Building index...")
    pipe.build_index()

    print("[3/3] Saving index...")
    pipe.save(args.index_prefix)
    print(f"  Saved to {args.index_prefix}.faiss and {args.index_prefix}.meta.json")

    if args.query:
        print("\nSearch results:\n----------------")
        for r in pipe.search(args.query, top_k=args.top_k):
            print(f"{r['rank']:>2}. score={r['score']:.4f} | {r['path']} [chunk {r['chunk_id']}]\n   {r['text'][:200].replace('\n',' ')}\n")
