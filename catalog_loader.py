"""Swappable medical coding catalog loader for US_BENCHMARK and INDIA_NHCX.

Supports loading licensed/official external JSON or CSV catalogs for:
- ICD-10
- SNOMED CT
- PM-JAY HBP 2.2 (replacing hardcoded ``HBP-*`` demo placeholders)
- CPT / RxNorm

When no external catalog path is supplied via ``MEDICLAIM_CATALOG_PATH``,
falls back to a minimal built-in demo catalog clearly tagged as demo data.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CatalogEntry:
    system: str
    code: str
    display: str
    profile: str
    source: str


_DEMO_NHCX_ENTRIES: tuple[CatalogEntry, ...] = (
    CatalogEntry("ICD10", "J18.9", "Pneumonia, unspecified organism", "INDIA_NHCX", "demo_placeholder"),
    CatalogEntry("ICD10", "I21.9", "Acute myocardial infarction, unspecified", "INDIA_NHCX", "demo_placeholder"),
    CatalogEntry("SNOMED_CT", "385093006", "Community acquired pneumonia", "INDIA_NHCX", "demo_placeholder"),
    CatalogEntry("HBP", "SB001A", "PM-JAY HBP 2.2 sample medical package (placeholder)", "INDIA_NHCX", "demo_placeholder"),
    CatalogEntry("HBP", "SC001A", "PM-JAY HBP 2.2 sample cardiac package (placeholder)", "INDIA_NHCX", "demo_placeholder"),
)

_DEMO_US_ENTRIES: tuple[CatalogEntry, ...] = (
    CatalogEntry("ICD10", "J18.9", "Pneumonia, unspecified organism", "US_BENCHMARK", "demo_placeholder"),
    CatalogEntry("CPT", "99223", "Initial hospital care, high severity", "US_BENCHMARK", "demo_placeholder"),
    CatalogEntry("RXNORM", "723", "Amoxicillin", "US_BENCHMARK", "demo_placeholder"),
)


class CodingCatalog:
    """In-memory lookup catalog loaded from JSON/CSV or demo defaults."""

    def __init__(self, entries: list[CatalogEntry], source: str) -> None:
        self.entries = entries
        self.source = source
        self._by_key: dict[tuple[str, str], CatalogEntry] = {
            (e.system.upper(), e.code.upper()): e for e in entries
        }

    def lookup(self, system: str, code: str) -> CatalogEntry | None:
        return self._by_key.get((system.strip().upper(), code.strip().upper()))

    def filter_system(self, system: str) -> list[CatalogEntry]:
        target = system.strip().upper()
        return [e for e in self.entries if e.system.upper() == target]

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        profile: str = "INDIA_NHCX",
    ) -> "CodingCatalog":
        resolved = path or os.getenv("MEDICLAIM_CATALOG_PATH")
        if not resolved:
            defaults = _DEMO_NHCX_ENTRIES if profile.upper() == "INDIA_NHCX" else _DEMO_US_ENTRIES
            return cls(list(defaults), source="demo_placeholder")

        catalog_path = Path(resolved)
        if not catalog_path.is_file():
            raise FileNotFoundError(f"Coding catalog file not found: {catalog_path}")

        suffix = catalog_path.suffix.lower()
        entries: list[CatalogEntry] = []
        if suffix == ".json":
            raw: Any = json.loads(catalog_path.read_text(encoding="utf-8"))
            rows = raw if isinstance(raw, list) else raw.get("entries", [])
            for item in rows:
                entries.append(
                    CatalogEntry(
                        system=str(item["system"]).upper(),
                        code=str(item["code"]),
                        display=str(item.get("display", "")),
                        profile=str(item.get("profile", profile)).upper(),
                        source=catalog_path.name,
                    )
                )
        elif suffix == ".csv":
            with catalog_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    entries.append(
                        CatalogEntry(
                            system=str(row["system"]).upper(),
                            code=str(row["code"]),
                            display=str(row.get("display", "")),
                            profile=str(row.get("profile", profile)).upper(),
                            source=catalog_path.name,
                        )
                    )
        else:
            raise ValueError(f"Unsupported catalog format: {suffix!r} (expected .json or .csv)")

        return cls(entries, source=str(catalog_path))


__all__ = ["CatalogEntry", "CodingCatalog"]
