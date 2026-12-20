"""Tests for search filter eligibility (year range + acts-cited substring)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import CaseLaw
from rag.finder import eligible_case_ids


def _db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _seed(db):
    db.add_all([
        CaseLaw(id=1, judgment_date="19 May, 1950", acts_cited="Preventive Detention Act"),
        CaseLaw(id=2, judgment_date="24/04/1973", acts_cited="Kerala Land Reforms Act"),
        CaseLaw(id=3, judgment_date="13 August, 1997", acts_cited="Constitution of India Articles 14, 21"),
        CaseLaw(id=4, judgment_date="10 January, 2020", acts_cited=None),
    ])
    db.commit()


def test_no_filters_returns_none():
    db = _db()
    _seed(db)
    assert eligible_case_ids(db, None, None, None) is None


def test_year_range_handles_both_date_formats():
    db = _db()
    _seed(db)
    assert eligible_case_ids(db, 1970, 2000, None) == {2, 3}


def test_acts_cited_substring_is_case_insensitive():
    db = _db()
    _seed(db)
    assert eligible_case_ids(db, None, None, "article") == {3}


def test_combined_filters_intersect():
    db = _db()
    _seed(db)
    assert eligible_case_ids(db, 1990, None, "constitution") == {3}


def test_no_match_returns_empty_set_not_none():
    db = _db()
    _seed(db)
    assert eligible_case_ids(db, 2100, None, None) == set()


if __name__ == "__main__":
    test_no_filters_returns_none()
    test_year_range_handles_both_date_formats()
    test_acts_cited_substring_is_case_insensitive()
    test_combined_filters_intersect()
    test_no_match_returns_empty_set_not_none()
    print("finder filters self-check passed")


def test_retrieve_drops_weak_tail_and_sibling_duplicates(monkeypatch):
    import numpy as np
    from db.models import CaseChunk
    from rag import finder
    db = _db()
    order = " ".join(f"para{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(200))
    db.add_all([
        CaseLaw(id=1, anonymized_text=order), CaseLaw(id=2, anonymized_text=order), CaseLaw(id=3), CaseLaw(id=4),
        CaseLaw(id=5, anonymized_text=order + " sibling order whose best chunk differs"),
        CaseChunk(id=11, case_id=1, chunk_index=0, chunk_text=order + "CWP 1"),
        CaseChunk(id=21, case_id=2, chunk_index=0, chunk_text=order + "CWP 2"),
        CaseChunk(id=31, case_id=3, chunk_index=0, chunk_text="unrelated land lease dispute"),
        CaseChunk(id=41, case_id=4, chunk_index=0, chunk_text="keyword-only hit on bail"),
        CaseChunk(id=51, case_id=5, chunk_index=1, chunk_text="a different passage of the same order"),
    ])
    db.commit()
    monkeypatch.setattr(finder, "embed_one", lambda q: np.array([1.0, 0.0]))
    monkeypatch.setattr(finder.vector_store, "search", lambda v, top_k: [
        {"id": 11, "score": 0.7}, {"id": 21, "score": 0.69}, {"id": 31, "score": 0.2}, {"id": 51, "score": 0.6}])
    monkeypatch.setattr(finder.keyword_search, "search", lambda db, q, top_k: [{"id": 41, "score": 3.0}])
    monkeypatch.setattr(finder.vector_store, "get_vector", lambda cid: np.array([0.45, 0.89]))
    out = finder.retrieve_chunks("q", db, top_k=5)
    assert [c["case_id"] for c in out] == [1, 4]
    assert out[1]["vector_score"] == 0.45
