"""Judgement Finder: embed the query, retrieve matching chunks via both vector
(semantic) and keyword (BM25) search, fuse the two rankings, merge back to cases.
"""
import difflib
import re

import numpy as np
from sqlalchemy.orm import Session

from db.models import CaseChunk, CaseLaw
from rag.embedder import embed_one
from rag import vector_store, keyword_search

YEAR_RE = re.compile(r"\d{4}")


def eligible_case_ids(
    db: Session, year_from: int | None, year_to: int | None, acts_cited: str | None
) -> set[int] | None:
    """Cases matching the given filters, or None if no filters were given (meaning:
    don't restrict). judgment_date is free text in inconsistent formats, but every
    format seen has an unambiguous 4-digit year, so that's what's filtered on."""
    if year_from is None and year_to is None and not acts_cited:
        return None
    query = db.query(CaseLaw.id, CaseLaw.judgment_date)
    if acts_cited:
        query = query.filter(CaseLaw.acts_cited.ilike(f"%{acts_cited}%"))
    if year_from is None and year_to is None:
        return {row.id for row in query.all()}
    ids = set()
    for row in query.all():
        match = YEAR_RE.search(row.judgment_date or "")
        if not match:
            continue
        year = int(match.group())
        if year_from is not None and year < year_from:
            continue
        if year_to is not None and year > year_to:
            continue
        ids.add(row.id)
    return ids

# Chunks-per-case means we must over-fetch chunk hits to end up with top_k distinct cases.
FANOUT = 8

# Reciprocal Rank Fusion: combine two heterogeneous-scale rankings (cosine similarity,
# BM25) by rank position instead of raw score, so no score normalization is needed.
# Standard constant from the RRF literature, not tuned for this corpus.
RRF_K = 60

# Reject the whole query if the best raw vector cosine score is below this, i.e.
# nothing in the corpus is even semantically plausible. Must check the raw score, not
# the fused RRF score - RRF collapses score magnitude into rank position, so it can't
# tell "weak because nothing fits" from "weak but still the best option available".
# Raw vector top scores separate cleanly on this corpus/embedding model: no-match
# queries land around 0.29-0.454, genuine matches 0.499-0.74. Threshold is the midpoint.
MIN_VECTOR_SCORE = 0.46

MIN_TAIL_SCORE = 0.40

DUPLICATE_RATIO = 0.8
DUPLICATE_JACCARD = 0.7


def _shingles(text: str, n: int = 5) -> set[str]:
    w = re.findall(r"[a-z]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def _is_duplicate(chunk: str, sh: set[str], kept: list[tuple[str, set[str]]]) -> bool:
    for k_chunk, k_sh in kept:
        if sh and k_sh and len(sh & k_sh) / len(sh | k_sh) >= DUPLICATE_JACCARD:
            return True
        m = difflib.SequenceMatcher(None, k_chunk, chunk)
        if m.quick_ratio() >= DUPLICATE_RATIO and m.ratio() >= DUPLICATE_RATIO:
            return True
    return False


def _rrf_fuse(*ranked_lists: list[dict]) -> dict[int, float]:
    """Each ranked_list is already sorted best-first: [{"id": ..., "score": ...}, ...].
    Returns {chunk_id: fused_score}, higher is better."""
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            fused[hit["id"]] = fused.get(hit["id"], 0.0) + 1.0 / (RRF_K + rank)
    return fused


def retrieve_chunks(
    query: str, db: Session, top_k: int = 5, allowed_case_ids: set[int] | None = None
) -> list[dict]:
    """Fused vector + keyword chunk hits in rank order, BEFORE merging to one-per-case.
    Shape: [{chunk_id, case_id, chunk_text, vector_score}], best-first. Empty if nothing
    in the corpus is even semantically plausible (the abstention floor). vector_score is
    the raw cosine (from the stored vector for a keyword-only hit); chunks below
    MIN_TAIL_SCORE and sibling orders of an already-kept case are dropped. allowed_case_ids, if given, restricts to that set.
    Both find_similar and answer generation share this so there's one retrieval path."""
    vec_q = embed_one(query)
    vector_hits = vector_store.search(vec_q, top_k=top_k * FANOUT)
    if not vector_hits or vector_hits[0]["score"] < MIN_VECTOR_SCORE:
        return []  # nothing in the corpus is even semantically plausible

    keyword_hits = keyword_search.search(db, query, top_k=top_k * FANOUT)
    fused = _rrf_fuse(vector_hits, keyword_hits)
    # RRF drives ranking order (rewards agreement between both signals), but its score
    # is a rank-based number with no meaning as a human-facing "similarity" percentage -
    vector_score_by_chunk = {h["id"]: h["score"] for h in vector_hits}
    best_vector_score = vector_hits[0]["score"]

    chunk_ids = [cid for cid, _ in sorted(fused.items(), key=lambda kv: -kv[1])]
    rows = {r.id: r for r in db.query(CaseChunk).filter(CaseChunk.id.in_(chunk_ids)).all()}

    case_ids = {r.case_id for r in rows.values()}
    texts = dict(db.query(CaseLaw.id, CaseLaw.anonymized_text).filter(CaseLaw.id.in_(case_ids)).all())

    out: list[dict] = []
    kept: dict[int, tuple[str, set[str]]] = {}
    dropped: set[int] = set()
    for cid in chunk_ids:
        row = rows.get(cid)
        if row is None or row.case_id in dropped:
            continue
        if allowed_case_ids is not None and row.case_id not in allowed_case_ids:
            continue
        score = vector_score_by_chunk.get(cid)
        if score is None:
            vec = vector_store.get_vector(cid)
            score = float(np.dot(vec, vec_q)) if vec is not None else best_vector_score
        if score < MIN_TAIL_SCORE:
            continue
        if row.case_id not in kept:
            sh = _shingles(texts.get(row.case_id) or "")
            if _is_duplicate(row.chunk_text, sh, list(kept.values())):
                dropped.add(row.case_id)
                continue
            kept[row.case_id] = (row.chunk_text, sh)
        out.append({
            "chunk_id": cid,
            "case_id": row.case_id,
            "chunk_text": row.chunk_text,
            "vector_score": round(score, 4),
        })
    return out


def find_similar(
    query: str, db: Session, top_k: int = 5, allowed_case_ids: set[int] | None = None
) -> list[dict]:
    """Return up to top_k distinct cases, each with its best-matching chunk as the
    snippet. Shape: [{case_id, score, snippet}], ordered by fused rank; score is the
    raw cosine similarity for display, not the fused value used to pick the order.
    allowed_case_ids, if given, restricts results to that set (used by search filters)."""
    best: dict[int, dict] = {}  # case_id -> hit; first (highest-ranked) chunk per case wins
    for c in retrieve_chunks(query, db, top_k=top_k, allowed_case_ids=allowed_case_ids):
        if c["case_id"] in best:
            continue
        best[c["case_id"]] = {
            "case_id": c["case_id"],
            "score": c["vector_score"],
            "snippet": c["chunk_text"],
        }
    return list(best.values())[:top_k]
