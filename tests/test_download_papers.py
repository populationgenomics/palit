"""Tests for palit.download_papers: which supplements go into an article's PDF."""

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject

from palit.download_papers import _mergeable_supplements, concatenate_pdfs


def write_pdf(path: Path, pages: int) -> Path:
    """A PDF of blank pages."""
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    writer.write(path)
    return path


def write_pdf_with_large_stream(path: Path, stream_bytes: int) -> Path:
    """A one-page PDF whose content stream holds *stream_bytes* bytes of comment."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=72, height=72)
    content = DecodedStreamObject()
    content.set_data(b"%" + b"x" * stream_bytes + b"\n")
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(path)
    return path


def write_pdf_with_annotation_without_subtype(path: Path) -> Path:
    """A one-page PDF whose annotation list holds an object that is no annotation."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=72, height=72)
    stray = writer._add_object(DictionaryObject({NameObject("/Type"): NameObject("/XRef")}))
    page[NameObject("/Annots")] = ArrayObject([stray])
    writer.write(path)
    return path


def test_supplements_within_the_page_budgets_are_kept_in_order(tmp_path: Path) -> None:
    first = write_pdf(tmp_path / "first.pdf", 2)
    too_long = write_pdf(tmp_path / "too_long.pdf", 4)
    second = write_pdf(tmp_path / "second.pdf", 3)
    over_total = write_pdf(tmp_path / "over_total.pdf", 2)

    kept = _mergeable_supplements(
        [first, too_long, second, over_total],
        max_pages_per_supplement=3,
        max_total_supplement_pages=6,
    )

    assert kept == [first, second]


def test_a_file_that_is_no_pdf_is_left_out(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    good = write_pdf(tmp_path / "good.pdf", 1)

    assert _mergeable_supplements([broken, good]) == [good]


def test_a_supplement_with_a_stream_above_the_pypdf_limit_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pypdf.filters.MAX_DECLARED_STREAM_LENGTH", 100)
    oversized = write_pdf_with_large_stream(tmp_path / "oversized.pdf", 500)
    good = write_pdf(tmp_path / "good.pdf", 1)

    assert _mergeable_supplements([oversized, good]) == [good]


def test_a_supplement_with_a_malformed_annotation_is_left_out(tmp_path: Path) -> None:
    malformed = write_pdf_with_annotation_without_subtype(tmp_path / "malformed.pdf")
    good = write_pdf(tmp_path / "good.pdf", 1)

    assert _mergeable_supplements([malformed, good]) == [good]


def test_an_unmergeable_supplement_uses_none_of_the_page_budget(tmp_path: Path) -> None:
    malformed = write_pdf_with_annotation_without_subtype(tmp_path / "malformed.pdf")
    good = write_pdf(tmp_path / "good.pdf", 1)

    kept = _mergeable_supplements([malformed, good], max_total_supplement_pages=1)

    assert kept == [good]


def test_the_merged_article_holds_no_page_of_an_unmergeable_supplement(tmp_path: Path) -> None:
    main = write_pdf(tmp_path / "main.pdf", 3)
    malformed = write_pdf_with_annotation_without_subtype(tmp_path / "malformed.pdf")
    good = write_pdf(tmp_path / "good.pdf", 2)
    merged = tmp_path / "article.pdf"

    concatenate_pdfs([main, *_mergeable_supplements([malformed, good])], merged)

    assert len(PdfReader(merged).pages) == 5
