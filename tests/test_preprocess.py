from __future__ import annotations

import numpy as np

from heraldpica_ocr.recog.preprocess import SIZE, normalise, prepare


def _page_with_glyph() -> np.ndarray:
    page = np.full((240, 300), 245, dtype=np.uint8)
    page[70:170, 110:190] = 20
    page[80:90, 120:180] = 245
    return page


def test_prepare_returns_64_square_uint8_for_ink_box() -> None:
    prepared = prepare(_page_with_glyph(), [100, 60, 200, 180])
    assert prepared.shape == (SIZE, SIZE)
    assert prepared.dtype == np.uint8
    assert prepared.min() < 100 and prepared.max() > 150


def test_prepare_rejects_blank_and_too_thin_regions() -> None:
    assert prepare(np.full((80, 80), 255, dtype=np.uint8), [10, 10, 60, 60]) is None
    page = _page_with_glyph()
    assert prepare(page, [100, 100, 105, 170]) is None


def test_normalise_is_monotonic_and_identity_for_flat() -> None:
    source = np.array([[10, 20], [30, 200]], dtype=np.uint8)
    stretched = normalise(source)
    assert stretched.shape == source.shape
    assert stretched[0, 0] <= stretched[0, 1] <= stretched[1, 0] <= stretched[1, 1]
    flat = np.full((4, 4), 77, dtype=np.uint8)
    assert np.array_equal(normalise(flat), flat)
