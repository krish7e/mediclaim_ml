"""Stage 1 verification tests for ingestion, fallback parsing, and clause grouping."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import mediclaim_ml.ingest as ingest
from mediclaim_ml.schemas import DocChunk, ExtractionQuality

PAGE_1_TEXT = (
    "Section 1.1 Eligibility\n"
    "A member must complete a 30-day waiting period before non-emergency care."
)
PAGE_2_TEXT = (
    "Clause 1.2 Room Rent\n"
    "Room rent is capped at 1% of the sum insured per day."
)
MOCK_PAGE_TEXTS = (PAGE_1_TEXT, PAGE_2_TEXT)
TABLE_MARKDOWN = (
    "| Benefit | Limit |\n"
    "| --- | --- |\n"
    "| Room rent | 1% of sum insured |"
)


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


class FakeBBox:
    def __init__(self, l: float, t: float, r: float, b: float) -> None:
        self.l = l
        self.t = t
        self.r = r
        self.b = b
        self.dump_calls = 0

    def model_dump(self):
        self.dump_calls += 1
        return {"l": self.l, "t": self.t, "r": self.r, "b": self.b}


class FakeProv:
    def __init__(self, page_no, bbox, charspan):
        self.page_no = page_no
        self.bbox = bbox
        self.charspan = charspan


class FakeItem:
    def __init__(self, text, prov):
        self.text = text
        self.prov = prov


class FakeTableItem:
    def __init__(self, markdown, prov):
        self._markdown = markdown
        self.prov = prov
        self.export_calls = 0

    def export_to_markdown(self, doc=None):
        self.export_calls += 1
        return self._markdown


class FakeDocument:
    def __init__(self, items, pages=None):
        self._items = list(items)
        self.pages = pages if pages is not None else {}

    def iterate_items(self):
        return [(item, 0) for item in self._items]


class FakeConverter:
    def __init__(self, document):
        self.document = document
        self.sources = []

    def convert(self, source):
        self.sources.append(source)
        return SimpleNamespace(document=self.document, status="success")


class FailingConverter:
    def convert(self, source):
        raise RuntimeError("simulated docling failure")


class FakePdfPage:
    def __init__(self, text="", width=612.0, height=792.0):
        self._text = text
        self.width = width
        self.height = height

    def extract_text(self):
        return self._text

    def extract_tables(self):
        return []


class FakePdf:
    def __init__(self, pages):
        self.pages = list(pages)
        self.closed = False

    def close(self):
        self.closed = True


class FakeImage:
    def __init__(self, size):
        self.size = size
        self.resize_calls = []

    def resize(self, size, *args):
        self.resize_calls.append((tuple(size), args))
        return FakeImage(tuple(size))


def _fake_pdfplumber(pages):
    created = []

    def _open(path):
        pdf = FakePdf(pages)
        created.append((path, pdf))
        return pdf

    module = SimpleNamespace(open=_open, created=created)
    return module


def _make_two_page_pdf_or_mock(tmp_path, monkeypatch):
    """Create a real 2-page PDF with reportlab, or a plain-text pdfplumber mock."""

    pdf_path = tmp_path / "synthetic_policy.pdf"
    if _module_available("reportlab") and _module_available("pdfplumber"):
        from reportlab.pdfgen import canvas

        pdf = canvas.Canvas(str(pdf_path), pagesize=(612, 792))
        for page_text in MOCK_PAGE_TEXTS:
            lines = page_text.split("\n")
            y = 720
            pdf.setFont("Helvetica", 12)
            for line in lines:
                pdf.drawString(72, y, line)
                y -= 20
            pdf.showPage()
        pdf.save()
        return pdf_path, "real_pdf"

    pdf_path.write_bytes(b"%PDF-1.7\n% plain-text mock for environments without reportlab\n")
    pages = [FakePdfPage(text) for text in MOCK_PAGE_TEXTS]
    monkeypatch.setattr(ingest, "pdfplumber", _fake_pdfplumber(pages))
    return pdf_path, "mock_pdf"


def _chunk(chunk_id: str, text: str, start: int, page_no: int = 1) -> DocChunk:
    return DocChunk(
        chunk_id=chunk_id,
        page_no=page_no,
        text=text,
        char_start=start,
        char_end=start + len(text),
        bbox={"x0": 0.0, "top": 0.0, "x1": 612.0, "bottom": 792.0},
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )


def test_two_page_fallback_pdf_ingestion(tmp_path, monkeypatch):
    pdf_path, mode = _make_two_page_pdf_or_mock(tmp_path, monkeypatch)

    chunks, quality, engine_used = ingest.ingest_document(
        pdf_path, doc_prefix="SYNTH", use_docling=False
    )

    assert engine_used == ingest.ENGINE_PDFPLUMBER
    assert isinstance(quality, ExtractionQuality)
    assert len(chunks) == 2
    assert [chunk.page_no for chunk in chunks] == [1, 2]
    assert "Section 1.1 Eligibility" in chunks[0].text
    assert "Clause 1.2 Room Rent" in chunks[1].text
    if mode == "real_pdf":
        assert chunks[0].text.index("Eligibility") < chunks[0].text.index("waiting period")

    ids = [chunk.chunk_id for chunk in chunks]
    assert ids == ["SYNTH-P1-0000", "SYNTH-P2-0000"]
    assert len(set(ids)) == len(ids)

    previous_end = 0
    for chunk in chunks:
        assert isinstance(chunk, DocChunk)
        assert chunk.char_start >= 0
        assert chunk.char_end > chunk.char_start
        assert chunk.char_start >= previous_end
        assert chunk.char_end - chunk.char_start == len(chunk.text)
        assert len(chunk.sha256) == 16
        assert chunk.sha256 == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
        assert chunk.bbox is not None
        previous_end = chunk.char_end

    assert quality.ocr_chunk_count == 0
    assert quality.ocr_total_chars == 0
    assert quality.ocr_chars_per_page == 0.0
    assert quality.ocr_missing_prov_ratio == 0.0
    assert quality.inferred_null_range_fields == 0
    assert 0.0 <= quality.ocr_missing_prov_ratio <= 1.0


def test_explicit_fallback_function_uses_pdfplumber(tmp_path, monkeypatch):
    pdf_path, _ = _make_two_page_pdf_or_mock(tmp_path, monkeypatch)

    chunks, quality, engine_used = ingest.extract_with_fallback(
        pdf_path, doc_prefix="EXPLICIT"
    )

    assert engine_used == ingest.ENGINE_PDFPLUMBER
    assert [chunk.chunk_id for chunk in chunks] == [
        "EXPLICIT-P1-0000",
        "EXPLICIT-P2-0000",
    ]
    assert quality.ocr_total_chars == 0


def test_docling_primary_iterates_all_provenance_entries(tmp_path, monkeypatch):
    full_text = f"{PAGE_1_TEXT}\n{PAGE_2_TEXT}"
    page_1_end = len(PAGE_1_TEXT)
    page_2_start = page_1_end + 1

    bbox_1 = FakeBBox(10.0, 20.0, 300.0, 40.0)
    bbox_2 = FakeBBox(10.0, 50.0, 310.0, 70.0)
    bbox_3 = FakeBBox(15.0, 100.0, 500.0, 160.0)

    multi_prov_item = FakeItem(
        text=full_text,
        prov=[
            FakeProv(page_no=1, bbox=bbox_1, charspan=(0, page_1_end)),
            FakeProv(page_no=2, bbox=bbox_2, charspan=(page_2_start, len(full_text))),
        ],
    )
    table_item = FakeTableItem(
        markdown=TABLE_MARKDOWN,
        prov=[FakeProv(page_no=2, bbox=bbox_3, charspan=None)],
    )
    document = FakeDocument(
        items=[multi_prov_item, table_item],
        pages={1: object(), 2: object()},
    )
    converter = FakeConverter(document)
    monkeypatch.setattr(ingest, "DocumentConverter", lambda: converter)

    pdf_path = tmp_path / "docling_policy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% converter is mocked\n")

    chunks, quality, engine_used = ingest.ingest_document(
        pdf_path, doc_prefix="DOC", allow_fallback=False
    )

    assert engine_used == ingest.ENGINE_DOCLING
    assert converter.sources == [pdf_path]
    assert len(chunks) == 3
    assert [chunk.page_no for chunk in chunks] == [1, 2, 2]

    assert chunks[0].text == PAGE_1_TEXT
    assert chunks[1].text == PAGE_2_TEXT
    assert chunks[2].text == TABLE_MARKDOWN
    assert table_item.export_calls == 1

    assert (chunks[0].char_start, chunks[0].char_end) == (0, page_1_end)
    assert (chunks[1].char_start, chunks[1].char_end) == (
        page_2_start,
        len(full_text),
    )
    # Missing provenance charspan gets a deterministic running offset.
    assert chunks[2].char_start >= chunks[1].char_end
    assert chunks[2].char_end == chunks[2].char_start + len(TABLE_MARKDOWN)

    assert chunks[0].bbox == bbox_1.model_dump()
    assert chunks[1].bbox == bbox_2.model_dump()
    assert chunks[2].bbox == bbox_3.model_dump()
    assert bbox_1.dump_calls == 2  # once by parser, once by the assertion above

    ids = [chunk.chunk_id for chunk in chunks]
    assert ids == ["DOC-P1-0000", "DOC-P2-0000", "DOC-P2-0001"]
    assert len(set(ids)) == 3
    for chunk in chunks:
        assert chunk.sha256 == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]

    assert quality.ocr_chunk_count == 0
    assert quality.ocr_total_chars == 0
    assert quality.ocr_chars_per_page == 0.0
    assert quality.ocr_missing_prov_ratio == 0.0
    assert quality.inferred_null_range_fields == 1  # table charspan inferred


def test_docling_missing_prov_emits_placeholder_provenance(tmp_path):
    orphan_item = SimpleNamespace(text="Orphan paragraph without provenance.")
    document = FakeDocument(items=[orphan_item], pages={})
    pdf_path = tmp_path / "orphan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% mocked\n")

    chunks, quality, engine_used = ingest.ingest_document(
        pdf_path,
        doc_prefix="ORPHAN",
        converter=FakeConverter(document),
        allow_fallback=False,
    )

    assert engine_used == ingest.ENGINE_DOCLING
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "ORPHAN-P0-0000"
    assert chunk.page_no == 0
    assert chunk.bbox is None
    assert chunk.char_start == 0
    assert chunk.char_end == len(chunk.text)
    assert quality.ocr_missing_prov_ratio == 1.0
    assert quality.inferred_null_range_fields == 3
    assert 0.0 <= quality.ocr_missing_prov_ratio <= 1.0


def test_docling_failure_falls_back_and_logs_engine(tmp_path, monkeypatch):
    pdf_path = tmp_path / "fallback_policy.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% fake pdf for fallback\n")
    pages = [FakePdfPage(text) for text in MOCK_PAGE_TEXTS]
    monkeypatch.setattr(ingest, "pdfplumber", _fake_pdfplumber(pages))
    monkeypatch.setattr(ingest, "DocumentConverter", lambda: FailingConverter())

    chunks, quality, engine_used = ingest.ingest_document(
        pdf_path,
        doc_prefix="FALLBACK",
        use_docling=True,
        allow_fallback=True,
    )

    assert engine_used == ingest.ENGINE_PDFPLUMBER
    assert [chunk.chunk_id for chunk in chunks] == [
        "FALLBACK-P1-0000",
        "FALLBACK-P2-0000",
    ]
    assert isinstance(quality, ExtractionQuality)

    with pytest.raises(ingest.DocumentExtractionError):
        ingest.ingest_document(
            pdf_path,
            doc_prefix="NOFALLBACK",
            use_docling=True,
            fallback=False,
        )


def test_scanned_pdf_ocr_caps_image_at_1540_and_uses_200_dpi(tmp_path, monkeypatch):
    pdf_path = tmp_path / "scanned.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% scanned mock\n")
    page = FakePdfPage(text="", width=612.0, height=792.0)
    monkeypatch.setattr(ingest, "pdfplumber", _fake_pdfplumber([page]))

    render_calls = []

    def fake_render(render_page, pdf_path_arg, page_index, dpi=200):
        render_calls.append((page_index, dpi))
        return FakeImage((4000, 2000))

    monkeypatch.setattr(ingest, "_render_pdf_page_to_image", fake_render)

    class FakeTesseract:
        def __init__(self):
            self.calls = []

        def image_to_string(self, image, lang=None, config=None):
            self.calls.append((image, lang, config))
            return "Section 4.1 OCR\nScanned text extracted from the page."

    fake_tesseract = FakeTesseract()
    monkeypatch.setattr(ingest, "pytesseract", fake_tesseract)

    chunks, quality, engine_used = ingest.ingest_document(
        pdf_path, doc_prefix="SCAN", use_docling=False
    )

    assert engine_used == ingest.ENGINE_PYTESSERACT
    assert render_calls == [(0, 200)]
    assert len(fake_tesseract.calls) == 1
    ocr_image, lang, config = fake_tesseract.calls[0]
    assert ocr_image.size == (1540, 770)
    assert max(ocr_image.size) == 1540
    assert lang == "eng"
    assert "--dpi 200" in config

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "SCAN-P1-0000"
    assert "Section 4.1 OCR" in chunks[0].text
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(chunks[0].text)
    assert chunks[0].bbox is not None

    assert quality.ocr_chunk_count == 1
    assert quality.ocr_total_chars == len(chunks[0].text)
    assert quality.ocr_chars_per_page == pytest.approx(len(chunks[0].text))
    assert quality.ocr_missing_prov_ratio == 0.0
    assert quality.inferred_null_range_fields == 0
    assert 0.0 <= quality.ocr_missing_prov_ratio <= 1.0


def test_image_fallback_uses_pytesseract(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image

    image_path = tmp_path / "scan.png"
    Image.new("RGB", (100, 50), color="white").save(image_path)

    class FakeTesseract:
        def __init__(self):
            self.calls = []

        def image_to_string(self, image, lang=None, config=None):
            self.calls.append((image.size, lang, config))
            return "Section 5.1\nImage OCR text."

    fake_tesseract = FakeTesseract()
    monkeypatch.setattr(ingest, "pytesseract", fake_tesseract)

    chunks, quality, engine_used = ingest.ingest_document(
        image_path, doc_prefix="IMG", use_docling=False
    )

    assert engine_used == ingest.ENGINE_PYTESSERACT
    assert fake_tesseract.calls[0][0] == (100, 50)
    assert "--dpi 200" in fake_tesseract.calls[0][2]
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "IMG-P1-0000"
    assert quality.ocr_chunk_count == 1
    assert quality.ocr_total_chars == len(chunks[0].text)
    assert quality.ocr_chars_per_page == pytest.approx(float(len(chunks[0].text)))
    assert quality.ocr_missing_prov_ratio == 0.0


def test_document_extraction_errors_are_loud(tmp_path):
    with pytest.raises(ingest.DocumentExtractionError):
        ingest.ingest_document(tmp_path / "does_not_exist.pdf", use_docling=False)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.touch()
    with pytest.raises(ingest.DocumentExtractionError, match="empty"):
        ingest.ingest_document(empty_pdf, use_docling=False)

    with pytest.raises(ingest.DocumentExtractionError):
        ingest.ingest_document(tmp_path, use_docling=False)

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("Not a PDF or image", encoding="utf-8")
    with pytest.raises(ingest.DocumentExtractionError, match="Unsupported"):
        ingest.ingest_document(unsupported, use_docling=False)


def test_empty_extraction_result_raises(tmp_path, monkeypatch):
    pdf_path = tmp_path / "blank_scan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% blank scan mock\n")
    page = FakePdfPage(text="", width=612.0, height=792.0)
    monkeypatch.setattr(ingest, "pdfplumber", _fake_pdfplumber([page]))
    monkeypatch.setattr(
        ingest,
        "_render_pdf_page_to_image",
        lambda *args, **kwargs: FakeImage((1000, 1000)),
    )

    class EmptyTesseract:
        def image_to_string(self, image, lang=None, config=None):
            return "   \n  "

    monkeypatch.setattr(ingest, "pytesseract", EmptyTesseract())

    with pytest.raises(ingest.DocumentExtractionError, match="No extractable text"):
        ingest.ingest_document(pdf_path, doc_prefix="BLANK", use_docling=False)


def test_chunk_policy_clauses_groups_headers_with_overlap():
    first_text = (
        "Section 2.1 Room Rent\n"
        "Room rent is capped at 1% of sum insured per day."
    )
    second_text = (
        "Exclusion: proportionate deduction applies when room rent exceeds the cap."
    )
    third_text = (
        "Section 2.2 Waiting Period\n"
        "A 30-day waiting period applies to non-emergency care."
    )
    fourth_text = (
        "Clause 2.3 Pre-existing Diseases\n"
        "Pre-existing diseases are excluded for 24 months."
    )

    first = _chunk("POL-P1-0000", first_text, 0, page_no=1)
    second = _chunk("POL-P1-0001", second_text, first.char_end + 1, page_no=1)
    third = _chunk("POL-P2-0000", third_text, second.char_end + 1, page_no=2)
    fourth = _chunk("POL-P2-0001", fourth_text, third.char_end + 1, page_no=2)

    clauses = ingest.chunk_policy_clauses(
        [first, second, third, fourth], overlap_ratio=0.12
    )

    assert len(clauses) == 3
    assert all(isinstance(clause, DocChunk) for clause in clauses)
    assert len({clause.chunk_id for clause in clauses}) == 3
    assert clauses[0].chunk_id == "POL-CL-0000"
    assert clauses[0].page_no == 1
    assert [clause.page_no for clause in clauses] == [1, 2, 2]

    assert "Section 2.1 Room Rent" in clauses[0].text
    assert "Exclusion: proportionate deduction" in clauses[0].text
    assert "Section 2.2 Waiting Period" in clauses[1].text
    assert "Clause 2.3 Pre-existing Diseases" in clauses[2].text

    for previous, current in zip(clauses, clauses[1:]):
        overlap_len = max(1, int(len(previous.text) * 0.12))
        assert current.text.startswith(previous.text[-overlap_len:])
        assert 0.10 <= overlap_len / len(previous.text) <= 0.15 or overlap_len == 1

    for clause in clauses:
        assert clause.char_start >= 0
        assert clause.char_end > clause.char_start
        assert clause.sha256 == hashlib.sha256(clause.text.encode("utf-8")).hexdigest()[:16]


def test_chunk_policy_clauses_splits_headers_inside_a_single_page_chunk():
    page_text = (
        "Section 1.1 Eligibility\nCoverage starts after 30 days.\n"
        "Section 1.2 Exclusions\nExperimental treatment is excluded.\n"
        "Clause 1.3 Appeals\nAppeals must be filed within 15 days."
    )
    single = _chunk("PAGE-P1-0000", page_text, 0)

    clauses = ingest.chunk_policy_clauses([single], overlap_ratio=0.12)

    assert len(clauses) == 3
    assert "Section 1.1 Eligibility" in clauses[0].text
    assert "Coverage starts after 30 days." in clauses[0].text
    assert "Experimental treatment is excluded." in clauses[1].text
    assert "Clause 1.3 Appeals" in clauses[2].text
    assert [clause.chunk_id for clause in clauses] == [
        "PAGE-CL-0000",
        "PAGE-CL-0001",
        "PAGE-CL-0002",
    ]


def test_chunk_policy_clauses_zero_overlap_and_no_headers():
    header_chunk = _chunk(
        "POL-P1-0000", "Section 1.1 Coverage\nCovered benefits are listed.", 0
    )
    next_chunk = _chunk(
        "POL-P1-0001", "Clause 1.2 Exclusions\nExclusions are listed.", 100
    )
    no_overlap = ingest.chunk_policy_clauses(
        [header_chunk, next_chunk], overlap_ratio=0.0
    )
    assert len(no_overlap) == 2
    assert no_overlap[1].text.startswith("Clause 1.2 Exclusions")
    assert no_overlap[1].text == "Clause 1.2 Exclusions\nExclusions are listed."

    plain_one = _chunk("PLAIN-P1-0000", "Plain policy paragraph one.", 0)
    plain_two = _chunk("PLAIN-P1-0001", "Plain policy paragraph two.", 30)
    unchanged = ingest.chunk_policy_clauses([plain_one, plain_two])
    assert unchanged == [plain_one, plain_two]

    with pytest.raises(ValueError):
        ingest.chunk_policy_clauses([header_chunk], overlap_ratio=1.0)
    with pytest.raises(ValueError):
        ingest.chunk_policy_clauses([header_chunk], overlap_ratio=-0.1)
