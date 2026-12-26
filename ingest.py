"""Stage 1 perception and ingestion for MediClaim.

Pipeline role
-------------
This module turns a PDF or scanned image into provenance-preserving
:class:`~mediclaim_ml.schemas.DocChunk` objects plus document-level quality
signals.  It deliberately does not make coverage or medical-necessity
decisions; it only extracts text and layout evidence for later retrieval,
policy-rule, and tabular-ML stages.

Engines
-------
1. ``docling`` (primary): layout-aware conversion in reading order, preserving
   tables as markdown and visiting every provenance entry on each item.
2. ``pdfplumber`` (fallback, digital PDFs): selectable-text extraction with
   page geometry.
3. ``pytesseract`` (fallback, scanned PDF pages and images): rendering at
   ``OCR_DPI`` (200), capping the longest image edge at 1540 px, then OCR.

A fallback is attempted only when Docling is unavailable or raises an error.
Unreadable and empty inputs always raise :class:`DocumentExtractionError`.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mediclaim_ml.schemas import DocChunk, ExtractionQuality

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
ENGINE_DOCLING = "docling"
ENGINE_PDFPLUMBER = "pdfplumber"
ENGINE_PYTESSERACT = "pytesseract"
ENGINE_PDFPLUMBER_PYTESSERACT = f"{ENGINE_PDFPLUMBER}+{ENGINE_PYTESSERACT}"
ENGINES = (
    ENGINE_DOCLING,
    ENGINE_PDFPLUMBER,
    ENGINE_PYTESSERACT,
    ENGINE_PDFPLUMBER_PYTESSERACT,
)

OCR_DPI = 200
OCR_MAX_LONGEST_EDGE = 1540
OCR_MAX_EDGE = OCR_MAX_LONGEST_EDGE
OCR_LANG = "eng"
OCR_PSM = 6

DEFAULT_CLAUSE_OVERLAP_RATIO = 0.12
MIN_DIGITAL_TEXT_CHARS = 20

SUPPORTED_PDF_SUFFIXES = frozenset({".pdf"})
SUPPORTED_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)
SUPPORTED_SUFFIXES = SUPPORTED_PDF_SUFFIXES | SUPPORTED_IMAGE_SUFFIXES

# These module-level hooks are intentionally lazy so importing ingest does not
# require the heavyweight perception stack.  They can also be replaced in tests.
DocumentConverter: Any = None
pdfplumber: Any = None
pytesseract: Any = None


# ---------------------------------------------------------------------------
# Errors and internal records
# ---------------------------------------------------------------------------
class DocumentExtractionError(RuntimeError):
    """Raised when a document cannot be read, parsed, or yields no text."""

    def __init__(
        self,
        message: str,
        *,
        path: str | Path | None = None,
        engine: str | None = None,
    ) -> None:
        self.path = str(path) if path is not None else None
        self.engine = engine
        super().__init__(message)


@dataclass
class _QualityAccumulator:
    page_count: int = 0
    ocr_chunk_count: int = 0
    ocr_total_chars: int = 0
    missing_prov_count: int = 0
    inferred_null_fields: int = 0


# ---------------------------------------------------------------------------
# Text and chunk helpers
# ---------------------------------------------------------------------------
def _normalize_text(text: str) -> str:
    """Return deterministic, layout-preserving normalized text.

    Newlines are retained so markdown tables keep their row structure.  Only
    line endings, non-breaking spaces, line-end whitespace, and runs of blank
    lines are normalized.
    """

    if not isinstance(text, str):
        return ""
    value = unicodedata.normalize("NFKC", text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = value.replace("\u00a0", " ")
    lines = [line.rstrip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _chunk_sha256(normalized_text: str) -> str:
    """Return the first 16 hex characters of SHA-256 over UTF-8 text."""

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]


def _safe_doc_prefix(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip("-._")
    return cleaned or "DOC"


def _resolve_doc_prefix(path: Path, doc_prefix: str | None) -> str:
    return _safe_doc_prefix(doc_prefix if doc_prefix is not None else path.stem)


def _make_chunk(
    *,
    doc_prefix: str,
    page_no: int,
    page_index: dict[int, int],
    text: str,
    char_start: int,
    char_end: int,
    bbox: dict[str, Any] | None,
) -> DocChunk:
    idx = page_index[page_no]
    page_index[page_no] = idx + 1
    return DocChunk(
        chunk_id=f"{doc_prefix}-P{page_no}-{idx:04d}",
        page_no=page_no,
        text=text,
        char_start=char_start,
        char_end=char_end,
        bbox=bbox,
        sha256=_chunk_sha256(text),
    )


def _finalize_quality(
    accumulator: _QualityAccumulator, chunks: Sequence[DocChunk]
) -> ExtractionQuality:
    page_count = accumulator.page_count
    if page_count <= 0:
        page_count = max((c.page_no for c in chunks if c.page_no > 0), default=1)
    page_count = max(page_count, 1)

    total_chunks = len(chunks)
    missing_ratio = (
        min(1.0, max(0.0, accumulator.missing_prov_count / total_chunks))
        if total_chunks
        else 0.0
    )
    return ExtractionQuality(
        ocr_chunk_count=accumulator.ocr_chunk_count,
        ocr_total_chars=accumulator.ocr_total_chars,
        ocr_chars_per_page=accumulator.ocr_total_chars / page_count,
        ocr_missing_prov_ratio=missing_ratio,
        inferred_null_range_fields=accumulator.inferred_null_fields,
    )


# ---------------------------------------------------------------------------
# Source validation
# ---------------------------------------------------------------------------
def _validate_source(source: str | Path) -> Path:
    try:
        path = Path(source)
    except TypeError as exc:
        raise DocumentExtractionError(f"Invalid document path: {source!r}") from exc

    try:
        exists = path.exists()
    except OSError as exc:
        raise DocumentExtractionError(f"Cannot access document: {path}", path=path) from exc
    if not exists:
        raise DocumentExtractionError(f"Document does not exist: {path}", path=path)
    if not path.is_file():
        raise DocumentExtractionError(f"Document path is not a file: {path}", path=path)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DocumentExtractionError(
            f"Unsupported document type '{suffix or '<none>'}' for {path.name}; "
            f"supported types: {supported}",
            path=path,
        )

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise DocumentExtractionError(f"Cannot stat document: {path}", path=path) from exc
    if size <= 0:
        raise DocumentExtractionError(f"Document is empty: {path}", path=path)

    try:
        with path.open("rb") as handle:
            if not handle.read(1):
                raise DocumentExtractionError(f"Document is empty: {path}", path=path)
    except DocumentExtractionError:
        raise
    except OSError as exc:
        raise DocumentExtractionError(
            f"Document is unreadable: {path} ({exc})", path=path
        ) from exc

    return path


# ---------------------------------------------------------------------------
# Docling primary engine
# ---------------------------------------------------------------------------
def _get_docling_converter_class() -> Any:
    global DocumentConverter
    if DocumentConverter is not None:
        return DocumentConverter
    try:
        from docling.document_converter import DocumentConverter as _DoclingConverter
    except Exception as exc:
        raise DocumentExtractionError(
            "Docling is not available (install the 'docling' package to enable "
            "the primary layout-aware parser).",
            engine=ENGINE_DOCLING,
        ) from exc
    DocumentConverter = _DoclingConverter
    return DocumentConverter


def _create_converter(converter: Any | None = None) -> Any:
    if converter is not None:
        return converter
    converter_cls = _get_docling_converter_class()
    try:
        return converter_cls()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not initialize Docling DocumentConverter: {exc}",
            engine=ENGINE_DOCLING,
        ) from exc


def _get_conversion_document(result: Any, path: Path) -> Any:
    if isinstance(result, dict):
        status = result.get("status")
        document = result.get("document")
    else:
        status = getattr(result, "status", None)
        document = getattr(result, "document", None)

    status_value = getattr(status, "value", status) if status is not None else None
    if isinstance(status_value, str):
        lowered = status_value.lower()
        if "fail" in lowered or "skip" in lowered:
            errors = (
                result.get("errors")
                if isinstance(result, dict)
                else getattr(result, "errors", None)
            )
            raise DocumentExtractionError(
                f"Docling conversion did not succeed for {path.name}: "
                f"status={status_value}, errors={errors}",
                path=path,
                engine=ENGINE_DOCLING,
            )

    if document is None and hasattr(result, "iterate_items"):
        document = result
    if document is None:
        raise DocumentExtractionError(
            f"Docling returned no document for {path.name}",
            path=path,
            engine=ENGINE_DOCLING,
        )
    return document


def _iter_docling_items(document: Any) -> Iterator[Any]:
    iterate = getattr(document, "iterate_items", None)
    if callable(iterate):
        entries = iterate()
        for entry in entries:
            # Docling yields (item, level) tuples in reading order.
            if isinstance(entry, tuple) and len(entry) == 2:
                yield entry[0]
            else:
                yield entry
        return

    # Last-resort compatibility for minimal document-like objects without
    # iterate_items(). Real Docling documents always have iterate_items().
    for attr in ("texts", "tables", "pictures"):
        values = getattr(document, attr, None) or []
        for item in values:
            yield item


def _try_table_exporter(exporter: Any, document: Any) -> str | None:
    attempts = (
        ((), {"doc": document}),
        ((), {}),
        ((document,), {}),
    )
    for args, kwargs in attempts:
        try:
            value = exporter(*args, **kwargs)
        except TypeError:
            continue
        except Exception:
            continue
        if isinstance(value, str) and value.strip():
            return value
    return None


def _table_grid_to_markdown(item: Any, document: Any) -> str | None:
    data = _object_get(item, "data")
    grid = _object_get(data, "grid")
    if not isinstance(grid, (list, tuple)) or not grid:
        return None

    rows: list[list[str]] = []
    for raw_row in grid:
        if not isinstance(raw_row, (list, tuple)):
            return None
        row: list[str] = []
        for cell in raw_row:
            if isinstance(cell, str):
                value = cell
            elif isinstance(cell, dict):
                value = str(cell.get("text", ""))
            else:
                value = _object_get(cell, "text")
                if not isinstance(value, str) or not value.strip():
                    getter = _object_get(cell, "_get_text")
                    if callable(getter):
                        try:
                            value = getter(doc=document)
                        except Exception:
                            value = ""
                if not isinstance(value, str):
                    value = ""
            row.append(value.replace("\n", " ").replace("|", "\\|").strip())
        rows.append(row)

    if not rows:
        return None
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return None
    rows = [row + [""] * (width - len(row)) for row in rows]

    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(lines)


def _extract_docling_item_text(item: Any, document: Any) -> str:
    label = _object_get(item, "label", "")
    label_value = getattr(label, "value", label)
    is_table_like = (
        _object_get(item, "data") is not None
        or str(label_value).lower() == "table"
        or item.__class__.__name__ == "TableItem"
    )

    markdown_exporter = _object_get(item, "export_to_markdown")
    if is_table_like and callable(markdown_exporter):
        markdown = _try_table_exporter(markdown_exporter, document)
        if markdown:
            return markdown

    text = _object_get(item, "text")
    if isinstance(text, str) and text.strip():
        return text

    if not is_table_like and callable(markdown_exporter):
        markdown = _try_table_exporter(markdown_exporter, document)
        if markdown:
            return markdown

    if is_table_like:
        grid_markdown = _table_grid_to_markdown(item, document)
        if grid_markdown:
            return grid_markdown

        html_exporter = _object_get(item, "export_to_html")
        if callable(html_exporter):
            html = _try_table_exporter(html_exporter, document)
            if html:
                return html

    return ""


def _object_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _coerce_page_no(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        page_no = int(value)
    except (TypeError, ValueError):
        return None
    return page_no if page_no > 0 else None


def _resolve_prov_bbox(prov: Any) -> dict[str, Any] | None:
    bbox = _object_get(prov, "bbox")
    if bbox is None:
        return None
    if isinstance(bbox, dict):
        return dict(bbox)

    model_dump = _object_get(bbox, "model_dump")
    if callable(model_dump):
        try:
            dumped = model_dump()
        except Exception:
            try:
                dumped = model_dump(mode="json")
            except Exception:
                dumped = None
        if isinstance(dumped, dict):
            return dumped

    # Minimal compatibility for simple bbox-like objects without model_dump.
    coords = {key: _object_get(bbox, key) for key in ("l", "t", "r", "b")}
    numeric = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in coords.values()
    )
    if numeric:
        result: dict[str, Any] = {key: float(value) for key, value in coords.items()}
        origin = _object_get(bbox, "coord_origin")
        if origin is not None:
            result["coord_origin"] = getattr(origin, "value", origin)
        return result
    return None


def _extract_prov_charspan(prov: Any, text_length: int) -> tuple[int, int] | None:
    raw_span = _object_get(prov, "charspan")
    if raw_span is None or isinstance(raw_span, (str, bytes)):
        return None
    try:
        start, end = int(raw_span[0]), int(raw_span[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if start < 0 or end <= start or start >= text_length:
        return None
    end = min(end, text_length)
    if end <= start:
        return None
    return start, end


def _slice_with_valid_span(
    raw_text: str, span: tuple[int, int]
) -> tuple[int, int, str] | None:
    start, end = span
    raw_segment = raw_text[start:end]
    normalized = _normalize_text(raw_segment)
    if not normalized:
        return None

    leading_ws = len(raw_segment) - len(raw_segment.lstrip())
    trailing_ws = len(raw_segment) - len(raw_segment.rstrip())
    adjusted_start = start + leading_ws
    adjusted_end = end - trailing_ws
    if adjusted_end <= adjusted_start:
        adjusted_start, adjusted_end = start, end
    return adjusted_start, adjusted_end, normalized


def _text_outside_spans(raw_text: str, spans: Sequence[tuple[int, int]]) -> str:
    ordered = sorted((max(0, start), min(len(raw_text), end)) for start, end in spans)
    pieces: list[str] = []
    cursor = 0
    for start, end in ordered:
        if end <= cursor:
            continue
        if start > cursor:
            pieces.append(raw_text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(raw_text):
        pieces.append(raw_text[cursor:])
    return "".join(pieces)


def _partition_text(text: str, parts: int) -> list[str]:
    """Deterministically split text into ``parts`` roughly equal pieces."""

    if parts <= 0:
        return []
    if parts == 1:
        return [text]
    length = len(text)
    if length == 0:
        return [""] * parts

    boundaries = [0]
    for index in range(1, parts):
        target = round(length * index / parts)
        bound = target
        # Prefer a whitespace boundary shortly after the target, then before it.
        for candidate in range(target, min(length, target + 40)):
            if text[candidate].isspace():
                bound = candidate + 1
                break
        else:
            for candidate in range(target, max(0, target - 40), -1):
                if candidate < length and text[candidate].isspace():
                    bound = candidate + 1
                    break
        if bound <= boundaries[-1]:
            bound = target
        boundaries.append(min(max(bound, boundaries[-1]), length))
    boundaries.append(length)

    pieces = [
        text[boundaries[i] : boundaries[i + 1]] for i in range(parts)
    ]
    return pieces


def _docling_page_count(document: Any, chunks: Sequence[DocChunk]) -> int:
    pages = _object_get(document, "pages")
    if isinstance(pages, dict):
        page_count = len(pages)
    elif isinstance(pages, (list, tuple, set)):
        page_count = len(pages)
    else:
        page_count = 0
    if page_count <= 0:
        page_count = max((chunk.page_no for chunk in chunks if chunk.page_no > 0), default=0)
    return page_count


def _chunks_from_docling_document(
    document: Any, doc_prefix: str
) -> tuple[list[DocChunk], ExtractionQuality]:
    chunks: list[DocChunk] = []
    page_index: dict[int, int] = defaultdict(int)
    running_cursor = 0
    accumulator = _QualityAccumulator()

    for item in _iter_docling_items(document):
        raw_text = _extract_docling_item_text(item, document)
        if not isinstance(raw_text, str) or not _normalize_text(raw_text):
            continue

        raw_provs = _object_get(item, "prov")
        if raw_provs is None:
            provs: list[Any] = []
        elif isinstance(raw_provs, (list, tuple)):
            provs = list(raw_provs)
        else:
            try:
                provs = list(raw_provs)
            except TypeError:
                provs = [raw_provs]

        # Items without provenance still emit their text, with explicit
        # placeholder provenance so the quality signal is measurable.
        if not provs:
            text = _normalize_text(raw_text)
            start = running_cursor
            end = start + len(text)
            running_cursor = end
            accumulator.inferred_null_fields += 3  # page, bbox, charspan
            accumulator.missing_prov_count += 1
            chunks.append(
                _make_chunk(
                    doc_prefix=doc_prefix,
                    page_no=0,
                    page_index=page_index,
                    text=text,
                    char_start=start,
                    char_end=end,
                    bbox=None,
                )
            )
            continue

        spans = [_extract_prov_charspan(prov, len(raw_text)) for prov in provs]
        valid_spans = [span for span in spans if span is not None]
        missing_indices = [i for i, span in enumerate(spans) if span is None]

        segment_by_index: dict[int, tuple[int, int | None, str]] = {}
        if not missing_indices:
            for i, span in enumerate(spans):
                assert span is not None
                sliced = _slice_with_valid_span(raw_text, span)
                if sliced is not None:
                    seg_start, seg_end, seg_text = sliced
                    segment_by_index[i] = (seg_start, seg_end, seg_text)
        else:
            for i, span in enumerate(spans):
                if span is None:
                    continue
                sliced = _slice_with_valid_span(raw_text, span)
                if sliced is not None:
                    seg_start, seg_end, seg_text = sliced
                    segment_by_index[i] = (seg_start, seg_end, seg_text)

            # Missing charspans are allocated deterministically from text not
            # covered by valid spans, split across the affected provenance items.
            remaining_text = _text_outside_spans(raw_text, valid_spans)
            missing_parts = _partition_text(remaining_text, len(missing_indices))
            for part_index, (missing_i, raw_part) in enumerate(
                zip(missing_indices, missing_parts)
            ):
                part_text = _normalize_text(raw_part)
                if part_text:
                    segment_by_index[missing_i] = (part_index, None, part_text)

        for i, prov in enumerate(provs):
            segment = segment_by_index.get(i)
            if segment is None:
                continue
            original_start, original_end, text = segment

            page_no = _coerce_page_no(_object_get(prov, "page_no"))
            if page_no is None:
                page_no = 0
                accumulator.inferred_null_fields += 1

            bbox = _resolve_prov_bbox(prov)
            if bbox is None:
                accumulator.inferred_null_fields += 1

            if spans[i] is None:
                # Deterministic running offset for a missing charspan.
                char_start = running_cursor
                char_end = char_start + len(text)
                running_cursor = char_end
                accumulator.inferred_null_fields += 1
            else:
                assert original_end is not None
                char_start, char_end = original_start, original_end
                running_cursor = max(running_cursor, char_end)

            if page_no <= 0 or bbox is None:
                accumulator.missing_prov_count += 1

            chunks.append(
                _make_chunk(
                    doc_prefix=doc_prefix,
                    page_no=page_no,
                    page_index=page_index,
                    text=text,
                    char_start=char_start,
                    char_end=char_end,
                    bbox=bbox,
                )
            )

    if not chunks:
        raise DocumentExtractionError(
            "Docling produced no extractable text chunks.", engine=ENGINE_DOCLING
        )

    accumulator.page_count = _docling_page_count(document, chunks)
    return chunks, _finalize_quality(accumulator, chunks)


def _extract_with_docling(
    path: Path,
    doc_prefix: str,
    *,
    converter: Any | None = None,
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    actual_converter = _create_converter(converter)
    try:
        result = actual_converter.convert(path)
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Docling conversion failed for {path.name}: {exc}",
            path=path,
            engine=ENGINE_DOCLING,
        ) from exc

    document = _get_conversion_document(result, path)
    try:
        chunks, quality = _chunks_from_docling_document(document, doc_prefix)
    except DocumentExtractionError as exc:
        if exc.path is None:
            exc.path = str(path)
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Docling document traversal failed for {path.name}: {exc}",
            path=path,
            engine=ENGINE_DOCLING,
        ) from exc
    return chunks, quality, ENGINE_DOCLING


# ---------------------------------------------------------------------------
# Fallback engine: pdfplumber + pytesseract
# ---------------------------------------------------------------------------
def _get_pdfplumber() -> Any:
    global pdfplumber
    if pdfplumber is not None:
        return pdfplumber
    try:
        import pdfplumber as _pdfplumber
    except Exception as exc:
        raise DocumentExtractionError(
            "pdfplumber is required for the digital-PDF fallback parser.",
            engine=ENGINE_PDFPLUMBER,
        ) from exc
    pdfplumber = _pdfplumber
    return pdfplumber


def _get_pytesseract() -> Any:
    global pytesseract
    if pytesseract is not None:
        return pytesseract
    try:
        import pytesseract as _pytesseract
    except Exception as exc:
        raise DocumentExtractionError(
            "pytesseract is required for OCR fallback on scanned PDFs/images.",
            engine=ENGINE_PYTESSERACT,
        ) from exc
    pytesseract = _pytesseract
    return pytesseract


_PIL_Image: Any = None
_PIL_ImageOps: Any = None


def _get_pil() -> tuple[Any, Any]:
    global _PIL_Image, _PIL_ImageOps
    if _PIL_Image is None:
        try:
            from PIL import Image as PILImage
            from PIL import ImageOps as PILImageOps
        except Exception as exc:
            raise DocumentExtractionError(
                "Pillow is required for image/OCR fallback parsing.",
                engine=ENGINE_PYTESSERACT,
            ) from exc
        _PIL_Image = PILImage
        _PIL_ImageOps = PILImageOps
    return _PIL_Image, _PIL_ImageOps


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _pdf_page_bbox(page: Any) -> dict[str, Any] | None:
    width = _safe_float(_object_get(page, "width"))
    height = _safe_float(_object_get(page, "height"))
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    return {
        "x0": 0.0,
        "top": 0.0,
        "x1": width,
        "bottom": height,
        "width": width,
        "height": height,
    }


def _extract_pdf_tables_markdown(page: Any) -> str:
    extractor = _object_get(page, "extract_tables")
    if not callable(extractor):
        return ""
    try:
        tables = extractor()
    except Exception:
        return ""
    if not isinstance(tables, (list, tuple)) or not tables:
        return ""

    rendered: list[str] = []
    for table in tables:
        if not isinstance(table, (list, tuple)) or not table:
            continue
        rows: list[list[str]] = []
        for raw_row in table:
            if not isinstance(raw_row, (list, tuple)):
                continue
            row = []
            for cell in raw_row:
                value = "" if cell is None else str(cell)
                value = _normalize_text(value).replace("\n", " ").replace("|", "\\|")
                row.append(value)
            rows.append(row)
        if not rows:
            continue
        width = max((len(row) for row in rows), default=0)
        if width == 0:
            continue
        rows = [row + [""] * (width - len(row)) for row in rows]
        lines = [
            "| " + " | ".join(rows[0]) + " |",
            "| " + " | ".join(["---"] * width) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
        rendered.append("\n".join(lines))
    return "\n\n".join(rendered)


def _extract_pdf_page_digital_text(page: Any) -> str:
    extractor = _object_get(page, "extract_text")
    if not callable(extractor):
        return ""
    try:
        text = extractor()
    except Exception as exc:
        raise DocumentExtractionError(
            f"pdfplumber failed to extract text from a PDF page: {exc}",
            engine=ENGINE_PDFPLUMBER,
        ) from exc
    text = text if isinstance(text, str) else ""
    table_markdown = _extract_pdf_tables_markdown(page)
    if table_markdown:
        text = f"{text.rstrip()}\n\n{table_markdown}" if text.strip() else table_markdown
    return text


def _is_usable_digital_text(text: str) -> bool:
    normalized = _normalize_text(text)
    return len(normalized) >= MIN_DIGITAL_TEXT_CHARS and any(
        char.isalnum() for char in normalized
    )


def _cap_longest_edge(image: Any, max_edge: int = OCR_MAX_LONGEST_EDGE) -> Any:
    size = _object_get(image, "size")
    if not isinstance(size, (list, tuple)) or len(size) < 2:
        return image
    width, height = size[0], size[1]
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        return image
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return image
    longest = max(width, height)
    if longest <= max_edge:
        return image

    if width >= height:
        new_width = max_edge
        new_height = max(1, int(round(height * (max_edge / width))))
    else:
        new_height = max_edge
        new_width = max(1, int(round(width * (max_edge / height))))

    resize = _object_get(image, "resize")
    if not callable(resize):
        return image
    try:
        pil_image, _ = _get_pil()
        resampling = getattr(getattr(pil_image, "Resampling", None), "LANCZOS", None)
    except DocumentExtractionError:
        resampling = None
    if resampling is not None:
        try:
            return resize((new_width, new_height), resampling)
        except TypeError:
            pass
    try:
        return resize((new_width, new_height))
    except Exception:
        return image


def _render_pdf_page_to_image(
    page: Any, pdf_path: Path, page_index: int, dpi: int = OCR_DPI
) -> Any:
    """Render one PDF page at ``dpi`` using pdfplumber/pypdfium2, PyMuPDF, or pdf2image."""

    errors: list[str] = []

    to_image = _object_get(page, "to_image")
    if callable(to_image):
        try:
            rendered = to_image(resolution=dpi)
            candidate = (
                _object_get(rendered, "original")
                or _object_get(rendered, "annotated")
                or rendered
            )
            if candidate is not None and _object_get(candidate, "size") is not None:
                return candidate
        except Exception as exc:
            errors.append(f"pdfplumber.to_image: {exc}")

    try:
        import fitz  # type: ignore[import-not-found]

        document = fitz.open(str(pdf_path))
        try:
            fitz_page = document.load_page(page_index)
            zoom = dpi / 72.0
            pixmap = fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pil_image, _ = _get_pil()
            return pil_image.open(io.BytesIO(pixmap.tobytes("png")))
        finally:
            document.close()
    except Exception as exc:
        errors.append(f"PyMuPDF: {exc}")

    try:
        from pdf2image import convert_from_path  # type: ignore[import-not-found]

        images = convert_from_path(
            str(pdf_path), dpi=dpi, first_page=page_index + 1, last_page=page_index + 1
        )
        if images:
            return images[0]
    except Exception as exc:
        errors.append(f"pdf2image: {exc}")

    detail = "; ".join(errors) if errors else "no renderer available"
    raise DocumentExtractionError(
        f"Unable to render scanned PDF page {page_index + 1} at {dpi} DPI: {detail}",
        path=pdf_path,
        engine=ENGINE_PYTESSERACT,
    )


def _ocr_image(image: Any) -> str:
    capped_image = _cap_longest_edge(image, OCR_MAX_LONGEST_EDGE)
    pytesseract_module = _get_pytesseract()
    config = f"--psm {OCR_PSM} --dpi {OCR_DPI}"
    try:
        text = pytesseract_module.image_to_string(
            capped_image, lang=OCR_LANG, config=config
        )
    except Exception as exc:
        raise DocumentExtractionError(
            f"pytesseract OCR failed: {exc}", engine=ENGINE_PYTESSERACT
        ) from exc
    return text if isinstance(text, str) else ""


def _extract_pdf_fallback(
    path: Path, doc_prefix: str, *, force_ocr: bool = False
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    pdfplumber_module = _get_pdfplumber()
    context_manager: Any = None
    pdf: Any = None
    try:
        opened = pdfplumber_module.open(path)
        direct_pages = _object_get(opened, "pages")
        if isinstance(direct_pages, (list, tuple)):
            pdf = opened
            pages = list(direct_pages)
        else:
            enter = _object_get(opened, "__enter__")
            exit_method = _object_get(opened, "__exit__")
            if callable(enter) and callable(exit_method):
                context_manager = opened
                pdf = enter()
                pages = list(pdf.pages)
            else:
                pdf = opened
                pages = list(pdf.pages)
    except Exception as exc:
        if context_manager is not None:
            try:
                context_manager.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                pass
        raise DocumentExtractionError(
            f"pdfplumber could not open {path.name}: {exc}",
            path=path,
            engine=ENGINE_PDFPLUMBER,
        ) from exc

    chunks: list[DocChunk] = []
    page_index: dict[int, int] = defaultdict(int)
    running_cursor = 0
    digital_chunks = 0
    accumulator = _QualityAccumulator()
    try:
        page_count = len(pages)
        if page_count <= 0:
            raise DocumentExtractionError(
                f"PDF contains no pages: {path.name}", path=path, engine=ENGINE_PDFPLUMBER
            )
        accumulator.page_count = page_count

        for page_no, page in enumerate(pages, start=1):
            digital_text = "" if force_ocr else _extract_pdf_page_digital_text(page)
            use_digital = (not force_ocr) and _is_usable_digital_text(digital_text)

            if use_digital:
                normalized = _normalize_text(digital_text)
                if normalized:
                    bbox = _pdf_page_bbox(page)
                    if bbox is None:
                        accumulator.inferred_null_fields += 1
                        accumulator.missing_prov_count += 1
                    char_start = running_cursor
                    char_end = char_start + len(normalized)
                    running_cursor = char_end
                    chunks.append(
                        _make_chunk(
                            doc_prefix=doc_prefix,
                            page_no=page_no,
                            page_index=page_index,
                            text=normalized,
                            char_start=char_start,
                            char_end=char_end,
                            bbox=bbox,
                        )
                    )
                    digital_chunks += 1
                    continue

            # Scanned page (or a page below the usable-digital-text threshold).
            try:
                page_image = _render_pdf_page_to_image(page, path, page_no - 1, OCR_DPI)
                ocr_text = _ocr_image(page_image)
            except DocumentExtractionError as exc:
                if exc.path is None:
                    exc.path = str(path)
                raise
            except Exception as exc:
                raise DocumentExtractionError(
                    f"OCR failed on page {page_no} of {path.name}: {exc}",
                    path=path,
                    engine=ENGINE_PYTESSERACT,
                ) from exc

            normalized = _normalize_text(ocr_text)
            if not normalized:
                # A page that is truly blank is skipped; if every page is
                # empty, the empty-result guard below fails loudly.
                continue

            bbox = _pdf_page_bbox(page)
            if bbox is None:
                accumulator.inferred_null_fields += 1
                accumulator.missing_prov_count += 1
            char_start = running_cursor
            char_end = char_start + len(normalized)
            running_cursor = char_end
            chunks.append(
                _make_chunk(
                    doc_prefix=doc_prefix,
                    page_no=page_no,
                    page_index=page_index,
                    text=normalized,
                    char_start=char_start,
                    char_end=char_end,
                    bbox=bbox,
                )
            )
            accumulator.ocr_chunk_count += 1
            accumulator.ocr_total_chars += len(normalized)
    finally:
        if context_manager is not None:
            try:
                context_manager.__exit__(None, None, None)
            except Exception:
                logger.debug("pdfplumber context exit raised for %s", path, exc_info=True)
        elif pdf is not None:
            close = _object_get(pdf, "close")
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("pdfplumber close() raised for %s", path, exc_info=True)

    if not chunks:
        raise DocumentExtractionError(
            f"No extractable text found in {path.name}.",
            path=path,
            engine=ENGINE_PDFPLUMBER,
        )

    if accumulator.ocr_chunk_count == 0:
        engine_used = ENGINE_PDFPLUMBER
    elif digital_chunks == 0:
        engine_used = ENGINE_PYTESSERACT
    else:
        engine_used = ENGINE_PDFPLUMBER_PYTESSERACT

    return chunks, _finalize_quality(accumulator, chunks), engine_used


def _extract_image_fallback(
    path: Path, doc_prefix: str
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    pil_image, pil_image_ops = _get_pil()
    try:
        with pil_image.open(path) as opened:
            opened.load()
            image = pil_image_ops.exif_transpose(opened) if pil_image_ops else opened
            image = image.convert("RGB") if _object_get(image, "convert") else image.copy()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unreadable image file {path.name}: {exc}",
            path=path,
            engine=ENGINE_PYTESSERACT,
        ) from exc

    try:
        ocr_text = _ocr_image(image)
    except DocumentExtractionError as exc:
        if exc.path is None:
            exc.path = str(path)
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"OCR failed for image {path.name}: {exc}",
            path=path,
            engine=ENGINE_PYTESSERACT,
        ) from exc

    normalized = _normalize_text(ocr_text)
    if not normalized:
        raise DocumentExtractionError(
            f"No extractable text found in image {path.name}.",
            path=path,
            engine=ENGINE_PYTESSERACT,
        )

    width, height = _object_get(image, "size") or (0, 0)
    bbox: dict[str, Any] | None
    if isinstance(width, (int, float)) and isinstance(height, (int, float)) and width > 0 and height > 0:
        bbox = {
            "x0": 0.0,
            "y0": 0.0,
            "x1": float(width),
            "y1": float(height),
            "width": float(width),
            "height": float(height),
        }
    else:
        bbox = None

    page_index: dict[int, int] = defaultdict(int)
    chunk = _make_chunk(
        doc_prefix=doc_prefix,
        page_no=1,
        page_index=page_index,
        text=normalized,
        char_start=0,
        char_end=len(normalized),
        bbox=bbox,
    )
    accumulator = _QualityAccumulator(
        page_count=1,
        ocr_chunk_count=1,
        ocr_total_chars=len(normalized),
        missing_prov_count=0 if bbox is not None else 1,
        inferred_null_fields=0 if bbox is not None else 1,
    )
    return [chunk], _finalize_quality(accumulator, [chunk]), ENGINE_PYTESSERACT


def _extract_fallback(
    path: Path, doc_prefix: str, *, force_ocr: bool = False
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_PDF_SUFFIXES:
        return _extract_pdf_fallback(path, doc_prefix, force_ocr=force_ocr)
    if suffix in SUPPORTED_IMAGE_SUFFIXES:
        return _extract_image_fallback(path, doc_prefix)
    raise DocumentExtractionError(
        f"Fallback parser does not support '{suffix or '<none>'}' files.",
        path=path,
    )


def extract_with_fallback(
    source: str | Path,
    doc_prefix: str | None = None,
    *,
    force_ocr: bool = False,
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    """Explicitly run the pdfplumber/pytesseract fallback parser."""

    path = _validate_source(source)
    prefix = _resolve_doc_prefix(path, doc_prefix)
    result = _extract_fallback(path, prefix, force_ocr=force_ocr)
    chunks, quality, engine_used = result
    logger.info(
        "Document ingestion complete: path=%s engine=%s chunks=%d ocr_chunks=%d",
        path.name,
        engine_used,
        len(chunks),
        quality.ocr_chunk_count,
    )
    return result


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def ingest_document(
    source: str | Path,
    doc_prefix: str | None = None,
    *,
    use_docling: bool = True,
    allow_fallback: bool = True,
    fallback: bool | None = None,
    force_ocr: bool = False,
    converter: Any | None = None,
) -> tuple[list[DocChunk], ExtractionQuality, str]:
    """Ingest a PDF/image and return ``(chunks, quality, engine_used)``.

    Parameters
    ----------
    source:
        Path to a PDF or image.
    doc_prefix:
        Prefix used in chunk IDs. Defaults to a sanitized filename stem.
    use_docling:
        Try Docling first. Set to ``False`` to force the explicit fallback
        parser.
    allow_fallback:
        Fall back to pdfplumber/pytesseract when Docling is unavailable or
        raises. Also accepts the ``fallback`` keyword alias.
    force_ocr:
        Fallback only: OCR every PDF page even when a text layer exists.
    converter:
        Optional injected Docling-compatible converter (useful for testing).
    """

    if fallback is not None:
        allow_fallback = bool(fallback)

    # Feature flag: fail loudly when MEDICLAIM_ENABLE_DOCLING=true instead of silently falling back.
    require_docling = os.getenv("MEDICLAIM_ENABLE_DOCLING", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if require_docling:
        use_docling = True
        allow_fallback = False

    path = _validate_source(source)
    prefix = _resolve_doc_prefix(path, doc_prefix)

    docling_error: Exception | None = None
    if use_docling:
        try:
            chunks, quality, engine_used = _extract_with_docling(
                path, prefix, converter=converter
            )
            logger.info(
                "Document ingestion complete: path=%s engine=%s chunks=%d ocr_chunks=%d",
                path.name,
                engine_used,
                len(chunks),
                quality.ocr_chunk_count,
            )
            return chunks, quality, engine_used
        except Exception as exc:
            docling_error = exc
            logger.warning(
                "Docling extraction failed for %s: %s%s",
                path.name,
                exc,
                "; attempting fallback parser" if allow_fallback else "",
            )
    elif not allow_fallback:
        raise DocumentExtractionError(
            "No extraction engine enabled: use_docling=False and fallback is disabled.",
            path=path,
        )

    if not allow_fallback:
        assert docling_error is not None
        if isinstance(docling_error, DocumentExtractionError):
            raise docling_error
        raise DocumentExtractionError(
            f"Docling extraction failed for {path.name}: {docling_error}",
            path=path,
            engine=ENGINE_DOCLING,
        ) from docling_error

    try:
        chunks, quality, engine_used = _extract_fallback(
            path, prefix, force_ocr=force_ocr
        )
    except DocumentExtractionError as fallback_error:
        if fallback_error.path is None:
            fallback_error.path = str(path)
        if docling_error is not None:
            raise DocumentExtractionError(
                f"Docling failed for {path.name} ({docling_error}); fallback parser "
                f"also failed ({fallback_error})",
                path=path,
                engine=fallback_error.engine or "fallback",
            ) from fallback_error
        raise
    except Exception as exc:
        if docling_error is not None:
            raise DocumentExtractionError(
                f"Docling failed for {path.name} ({docling_error}); fallback parser "
                f"crashed ({exc})",
                path=path,
            ) from exc
        raise DocumentExtractionError(
            f"Fallback extraction failed for {path.name}: {exc}", path=path
        ) from exc

    logger.info(
        "Document ingestion complete: path=%s engine=%s chunks=%d ocr_chunks=%d",
        path.name,
        engine_used,
        len(chunks),
        quality.ocr_chunk_count,
    )
    return chunks, quality, engine_used


# Common aliases used by callers and API layers.
extract_chunks_with_provenance = ingest_document
extract_document = ingest_document
ingest_pdf = ingest_document
extract_pdf = ingest_document
parse_document = ingest_document
ingest_with_fallback = extract_with_fallback


# ---------------------------------------------------------------------------
# Policy clause grouping
# ---------------------------------------------------------------------------
_CLAUSE_HEADER_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:"
    r"(?i:(?:section|clause|article)[ \t]+"
    r"(?:[0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[A-Z0-9]+)*|[IVXLC]+)\b)"
    r"|[0-9]+(?:\.[0-9]+)+\.?"
    r"|[0-9]+[.)](?=[ \t]+\S)"
    r"|[0-9]+(?=[ \t]+[A-Z][A-Za-z])"
    r")",
    re.MULTILINE,
)


@dataclass
class _ClauseSegment:
    chunk: DocChunk
    text: str
    char_start: int
    char_end: int
    is_header: bool


def _split_chunk_on_headers(chunk: DocChunk) -> list[_ClauseSegment]:
    text = chunk.text
    matches = list(_CLAUSE_HEADER_RE.finditer(text))
    header_starts: list[int] = []
    for match in matches:
        start = match.start()
        # Anchor to the actual line content, ignoring any leading spaces.
        line_start = start
        while line_start < len(text) and text[line_start] in " \t":
            line_start += 1
        if not header_starts or line_start > header_starts[-1]:
            header_starts.append(line_start)

    if not header_starts:
        stripped = text.strip()
        if not stripped:
            return []
        leading = len(text) - len(text.lstrip())
        trailing = len(text) - len(text.rstrip())
        return [
            _ClauseSegment(
                chunk=chunk,
                text=stripped,
                char_start=chunk.char_start + leading,
                char_end=max(chunk.char_start + leading, chunk.char_end - trailing),
                is_header=False,
            )
        ]

    boundaries = [0] + [s for s in header_starts if s > 0] + [len(text)]
    header_set = set(header_starts)
    segments: list[_ClauseSegment] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        raw_piece = text[start:end]
        stripped = raw_piece.strip()
        if not stripped:
            continue
        leading = len(raw_piece) - len(raw_piece.lstrip())
        trailing = len(raw_piece) - len(raw_piece.rstrip())
        seg_start = chunk.char_start + start + leading
        seg_end = chunk.char_start + end - trailing
        if seg_end <= seg_start:
            seg_start, seg_end = chunk.char_start + start, chunk.char_start + end
        segments.append(
            _ClauseSegment(
                chunk=chunk,
                text=stripped,
                char_start=seg_start,
                char_end=seg_end,
                is_header=start in header_set,
            )
        )
    return segments


def _group_prefix(chunk_id: str) -> str:
    match = re.match(r"^(.*?)-P\d+-\d+$", chunk_id)
    if match and match.group(1):
        return match.group(1)
    return _safe_doc_prefix(chunk_id) if chunk_id else "POLICY"


def chunk_policy_clauses(
    chunks: Sequence[DocChunk], overlap_ratio: float = DEFAULT_CLAUSE_OVERLAP_RATIO
) -> list[DocChunk]:
    """Group policy chunks on section/clause/numbered headers.

    Each returned :class:`DocChunk` contains one clause (its header and all
    following text up to the next header) plus a suffix-overlap from the
    previous clause so exclusions remain adjacent to their parent conditions.
    If no clause headers are present, the original chunks are returned
    unchanged. New chunk IDs use ``{doc_prefix}-CL-{idx:04d}``.
    """

    if not isinstance(overlap_ratio, (int, float)) or isinstance(overlap_ratio, bool):
        raise ValueError("overlap_ratio must be a number in [0, 1).")
    if not 0.0 <= float(overlap_ratio) < 1.0:
        raise ValueError("overlap_ratio must be in [0, 1).")

    if not chunks:
        return []

    all_segments: list[_ClauseSegment] = []
    for chunk in chunks:
        all_segments.extend(_split_chunk_on_headers(chunk))

    if not all_segments or not any(seg.is_header for seg in all_segments):
        return list(chunks)

    groups: list[list[_ClauseSegment]] = []
    current: list[_ClauseSegment] = []
    for segment in all_segments:
        if segment.is_header:
            if current:
                groups.append(current)
            current = [segment]
        elif current:
            current.append(segment)
        else:
            current = [segment]
    if current:
        groups.append(current)

    if not groups:
        return list(chunks)

    # Prefix for IDs comes from the first input chunk, typically the document.
    prefix = _group_prefix(chunks[0].chunk_id)
    result: list[DocChunk] = []
    previous_text = ""
    previous_end = 0

    for group_idx, group in enumerate(groups):
        # Join pieces from the same source chunk with a newline, and pieces
        # from different source chunks with a blank line.
        parts: list[str] = [group[0].text]
        for previous_segment, segment in zip(group, group[1:]):
            separator = (
                "\n"
                if previous_segment.chunk.chunk_id == segment.chunk.chunk_id
                else "\n\n"
            )
            parts.append(separator + segment.text)
        group_text = "".join(parts).strip()
        if not group_text:
            continue

        group_start = min(seg.char_start for seg in group)
        group_end = max(seg.char_end for seg in group)
        group_end = max(group_end, group_start)
        bbox = group[0].chunk.bbox

        text = group_text
        char_start = group_start
        if group_idx > 0 and overlap_ratio > 0.0 and previous_text:
            overlap_len = max(1, int(len(previous_text) * float(overlap_ratio)))
            overlap_len = min(overlap_len, len(previous_text))
            overlap_text = previous_text[-overlap_len:]
            text = f"{overlap_text}\n{group_text}"
            char_start = min(group_start, max(0, previous_end - overlap_len))

        new_chunk = DocChunk(
            chunk_id=f"{prefix}-CL-{len(result):04d}",
            page_no=group[0].chunk.page_no,
            text=text,
            char_start=max(0, char_start),
            char_end=max(group_end, max(0, char_start)),
            bbox=bbox,
            sha256=_chunk_sha256(text),
        )
        result.append(new_chunk)
        previous_text = text
        previous_end = new_chunk.char_end

    return result


__all__ = [
    "DEFAULT_CLAUSE_OVERLAP_RATIO",
    "ENGINES",
    "ENGINE_DOCLING",
    "ENGINE_PDFPLUMBER",
    "ENGINE_PDFPLUMBER_PYTESSERACT",
    "ENGINE_PYTESSERACT",
    "MIN_DIGITAL_TEXT_CHARS",
    "OCR_DPI",
    "OCR_LANG",
    "OCR_MAX_EDGE",
    "OCR_MAX_LONGEST_EDGE",
    "OCR_PSM",
    "SUPPORTED_IMAGE_SUFFIXES",
    "SUPPORTED_PDF_SUFFIXES",
    "SUPPORTED_SUFFIXES",
    "DocumentExtractionError",
    "chunk_policy_clauses",
    "extract_chunks_with_provenance",
    "extract_document",
    "extract_pdf",
    "extract_with_fallback",
    "ingest_document",
    "ingest_pdf",
    "ingest_with_fallback",
    "parse_document",
]
