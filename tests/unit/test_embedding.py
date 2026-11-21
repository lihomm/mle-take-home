from datetime import UTC, datetime

import numpy as np
import pytest

from similar.embedding import DIMENSIONS, Embedder, embedding_text, text_hash
from similar.events import Upsert


def upsert(**overrides) -> Upsert:
    fields = dict(
        registration_number="SYN-001869",
        updated_at=datetime(2026, 8, 14, tzinfo=UTC),
        company_name="Seri Golden Plastik PLT",
        nature_of_business=None,
        industry="Manufacturing",
        state="Perak",
    )
    return Upsert(**fields | overrides)


def test_description_is_embedded_when_present():
    assert embedding_text(upsert(nature_of_business="Boutique hotel in Penang")) == (
        "Boutique hotel in Penang",
        "description",
    )


def test_fallback_uses_industry_and_name():
    assert embedding_text(upsert()) == ("Manufacturing. Seri Golden Plastik PLT", "fallback")


def test_fallback_without_industry_uses_name():
    assert embedding_text(upsert(industry=None)) == ("Seri Golden Plastik PLT", "fallback")


def test_text_hash_is_stable():
    assert text_hash("Boutique hotel") == text_hash("Boutique hotel") != text_hash("Boutique hotels")


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_vectors_are_unit_length_and_384_wide(embedder):
    vectors = embedder.embed(["Boutique hotel in Penang", "Hotel butik di Penang"])
    assert [v.shape for v in vectors] == [(DIMENSIONS,), (DIMENSIONS,)]
    assert np.allclose([np.linalg.norm(v) for v in vectors], 1.0, atol=1e-5)


def test_translation_beats_shared_city(embedder):
    """The failure that ruled out bge-small-en (DESIGN.md §6): business must outweigh language and city."""
    cafe_en, cafe_ms, parcel_en = embedder.embed(
        [
            "Operating cafes and coffee shops in the Klang Valley",
            "Mengusahakan kedai kopi dan kafe di Penang",
            "Last-mile parcel delivery across the Klang Valley",
        ]
    )
    assert cafe_en @ cafe_ms > cafe_en @ parcel_en


def test_empty_input(embedder):
    assert embedder.embed([]) == []
