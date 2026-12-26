"""Stage 3 clinical/billing code linking and drug safety evidence.

This module provides two complementary capabilities:

1. Deterministic code linking from :class:`DocChunk` text to
   :class:`CodeCandidate` objects using a medical synonym dictionary, explicit
   ICD-10/CPT regex validation, and an optional lazy SapBERT bi-encoder hook.
2. Drug normalization through RxNav plus label/warning evidence from openFDA,
   with an explicit offline fixture mode so unit tests and CI never require
   network access.

All drug flags are decision-support evidence only and are never a substitute
for clinician or pharmacist medication review.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote, quote_plus

from mediclaim_ml import config
from mediclaim_ml.schemas import CodeCandidate, DocChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
ICD10_PATTERN = r"^[A-TV-Z][0-9]{2}(\.[0-9A-Za-z]{1,4})?$"
CPT_PATTERN = r"^[0-9]{5}$"
HBP_PACKAGE_PATTERN = r"^HBP-[A-Z0-9][A-Z0-9_-]*$"

_ICD10_RE = re.compile(ICD10_PATTERN)
_CPT_RE = re.compile(CPT_PATTERN)
_HBP_RE = re.compile(HBP_PACKAGE_PATTERN)

_ICD10_IN_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-TV-Z][0-9]{2}(?:\.[0-9A-Za-z]{1,4})?)(?![A-Za-z0-9])"
)
_CPT_IN_TEXT_RE = re.compile(r"(?<![0-9A-Za-z])([0-9]{5})(?![0-9A-Za-z])")
_HBP_IN_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(HBP-[A-Z0-9][A-Z0-9_-]*)(?![A-Za-z0-9])"
)

VALID_CODE_SYSTEMS = ("CPT", "ICD10", "RXNORM", "SNOMED_CT", "HBP")

DEFAULT_TOP_K = 5
DEFAULT_SAPBERT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
DEFAULT_HTTP_TIMEOUT = 5.0

RXN_APPROXIMATE_URL = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
RXN_PROPERTIES_URL = "https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_LABEL_QUERY_TEMPLATE = (
    'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"{drug}"&limit=1'
)

DRUG_DISCLAIMER = (
    "Decision-support evidence only; NOT a substitute for clinician "
    "medication review."
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class CodeLinkingError(RuntimeError):
    """Raised when code linking or the optional neural hook cannot run."""


class DrugLookupUnavailable(RuntimeError):
    """Internal signal that an HTTP lookup failed and fallback is appropriate."""


# ---------------------------------------------------------------------------
# Format validators and system normalization
# ---------------------------------------------------------------------------
def is_valid_icd10(code: str) -> bool:
    """Return True when ``code`` matches the required ICD-10-CM pattern."""

    return isinstance(code, str) and _ICD10_RE.fullmatch(code) is not None


def is_valid_cpt(code: str) -> bool:
    """Return True when ``code`` matches the required 5-digit CPT pattern."""

    return isinstance(code, str) and _CPT_RE.fullmatch(code) is not None


def is_valid_hbp_package(code: str) -> bool:
    """Return True for placeholder HBP package codes used by INDIA_NHCX."""

    return isinstance(code, str) and _HBP_RE.fullmatch(code) is not None


def is_valid_code_format(system: str, code: str) -> bool:
    """Validate known code formats; unknown/placeholder systems require non-empty."""

    normalized_system = normalize_code_system(system)
    if not isinstance(code, str) or not code.strip():
        return False
    code = code.strip()
    if normalized_system == "ICD10":
        return is_valid_icd10(code)
    if normalized_system == "CPT":
        return is_valid_cpt(code)
    if normalized_system == "HBP":
        return is_valid_hbp_package(code)
    return True


def normalize_code_system(system: str) -> str:
    """Normalize friendly system names to the schema's Literal values."""

    if not isinstance(system, str) or not system.strip():
        raise ValueError("system must be a non-empty string.")
    key = re.sub(r"[^A-Z0-9]+", "_", system.strip().upper()).strip("_")
    aliases = {
        "ICD_10": "ICD10",
        "ICD10CM": "ICD10",
        "ICD_10_CM": "ICD10",
        "CPT4": "CPT",
        "RXNORM": "RXNORM",
        "RX_NORM": "RXNORM",
        "SNOMED": "SNOMED_CT",
        "SNOMEDCT": "SNOMED_CT",
        "SNOMED_CT": "SNOMED_CT",
        "HBP": "HBP",
        "HBP_PACKAGE": "HBP",
    }
    normalized = aliases.get(key, key)
    if normalized not in VALID_CODE_SYSTEMS:
        raise ValueError(
            f"Unsupported code system {system!r}; expected one of "
            f"{', '.join(VALID_CODE_SYSTEMS)}."
        )
    return normalized


def _resolve_profile(profile: str | None) -> tuple[str, dict[str, str]]:
    resolved = profile if profile is not None else getattr(config, "CODING_PROFILE", None)
    if not isinstance(resolved, str) or resolved not in config.CODING_PROFILES:
        raise ValueError(
            f"Unknown CODING_PROFILE {resolved!r}; expected one of "
            f"{', '.join(config.CODING_PROFILES)}."
        )
    return resolved, dict(config.CODING_PROFILES[resolved])


# ---------------------------------------------------------------------------
# Deterministic medical synonym/code dictionary
# ---------------------------------------------------------------------------
# Codes are profile-selectable: e.g. a cataract surgery concept carries both the
# US CPT code and the placeholder Indian HBP package code.
_MEDICAL_CONCEPTS: tuple[dict[str, Any], ...] = (
    {
        "concept_id": "type2_diabetes",
        "display": "Type 2 diabetes mellitus",
        "synonyms": (
            "type 2 diabetes mellitus",
            "type 2 diabetes",
            "diabetes mellitus type 2",
            "t2dm",
        ),
        "codes": {"ICD10": "E11.9", "SNOMED_CT": "44054006"},
    },
    {
        "concept_id": "essential_hypertension",
        "display": "Essential hypertension",
        "synonyms": ("essential hypertension", "hypertension", "high blood pressure"),
        "codes": {"ICD10": "I10", "SNOMED_CT": "59621000"},
    },
    {
        "concept_id": "acute_myocardial_infarction",
        "display": "Acute myocardial infarction",
        "synonyms": (
            "acute myocardial infarction",
            "myocardial infarction",
            "heart attack",
            "stemi",
            "nstemi",
        ),
        "codes": {"ICD10": "I21.9", "SNOMED_CT": "57054005"},
    },
    {
        "concept_id": "pneumonia",
        "display": "Pneumonia",
        "synonyms": ("community acquired pneumonia", "community-acquired pneumonia", "pneumonia"),
        "codes": {"ICD10": "J18.9", "SNOMED_CT": "385093006"},
    },
    {
        "concept_id": "asthma",
        "display": "Asthma",
        "synonyms": ("bronchial asthma", "asthma"),
        "codes": {"ICD10": "J45.909", "SNOMED_CT": "195967001"},
    },
    {
        "concept_id": "knee_osteoarthritis",
        "display": "Osteoarthritis of knee",
        "synonyms": ("knee osteoarthritis", "osteoarthritis of knee", "knee oa"),
        "codes": {"ICD10": "M17.9", "SNOMED_CT": "239873007"},
    },
    {
        "concept_id": "cataract",
        "display": "Cataract",
        "synonyms": ("senile cataract", "cataract"),
        "codes": {"ICD10": "H25.9", "SNOMED_CT": "193570009"},
    },
    {
        "concept_id": "chronic_kidney_disease",
        "display": "Chronic kidney disease",
        "synonyms": ("chronic kidney disease", "chronic renal disease", "ckd"),
        "codes": {"ICD10": "N18.9", "SNOMED_CT": "709044004"},
    },
    {
        "concept_id": "hypothyroidism",
        "display": "Hypothyroidism",
        "synonyms": ("hypothyroidism", "underactive thyroid"),
        "codes": {"ICD10": "E03.9", "SNOMED_CT": "40930008"},
    },
    {
        "concept_id": "office_visit",
        "display": "Office or outpatient visit",
        "synonyms": (
            "office visit",
            "outpatient consultation",
            "outpatient visit",
            "follow-up consultation",
        ),
        "codes": {"CPT": "99213", "HBP": "HBP-OPD-001"},
    },
    {
        "concept_id": "cataract_surgery",
        "display": "Cataract surgery with intraocular lens",
        "synonyms": (
            "cataract surgery with intraocular lens",
            "cataract extraction with intraocular lens",
            "cataract surgery",
            "phacoemulsification",
        ),
        "codes": {"CPT": "66984", "HBP": "HBP-CAT-001"},
    },
    {
        "concept_id": "total_knee_arthroplasty",
        "display": "Total knee arthroplasty",
        "synonyms": ("total knee arthroplasty", "knee replacement", "knee arthroplasty"),
        "codes": {"CPT": "27447", "HBP": "HBP-ORTH-001"},
    },
    {
        "concept_id": "coronary_angioplasty",
        "display": "Percutaneous coronary intervention",
        "synonyms": (
            "percutaneous coronary intervention",
            "coronary angioplasty",
            "coronary stent placement",
            "pci",
        ),
        "codes": {"CPT": "92928", "HBP": "HBP-CARD-001"},
    },
    {
        "concept_id": "laparoscopic_appendectomy",
        "display": "Laparoscopic appendectomy",
        "synonyms": ("laparoscopic appendectomy", "appendectomy"),
        "codes": {"CPT": "44970", "HBP": "HBP-SURG-001"},
    },
    {
        "concept_id": "normal_vaginal_delivery",
        "display": "Normal vaginal delivery",
        "synonyms": ("normal vaginal delivery", "normal delivery", "vaginal delivery"),
        "codes": {"CPT": "59400", "HBP": "HBP-MAT-001"},
    },
    {
        "concept_id": "hemodialysis",
        "display": "Hemodialysis session",
        "synonyms": ("hemodialysis session", "hemodialysis", "dialysis session"),
        "codes": {"CPT": "90935", "HBP": "HBP-RENAL-001"},
    },
    {
        "concept_id": "brain_mri",
        "display": "Magnetic resonance imaging of brain",
        "synonyms": (
            "magnetic resonance imaging of brain",
            "brain mri",
            "mri brain",
        ),
        "codes": {"CPT": "70553", "HBP": "HBP-RAD-001"},
    },
    {
        "concept_id": "metformin",
        "display": "Metformin",
        "synonyms": ("metformin hydrochloride", "metformin", "glucophage"),
        "codes": {"RXNORM": "6809"},
    },
    {
        "concept_id": "warfarin",
        "display": "Warfarin",
        "synonyms": ("warfarin sodium", "warfarin", "coumadin"),
        "codes": {"RXNORM": "11289"},
    },
    {
        "concept_id": "ibuprofen",
        "display": "Ibuprofen",
        "synonyms": ("ibuprofen", "advil", "brufen"),
        "codes": {"RXNORM": "5640"},
    },
    {
        "concept_id": "aspirin",
        "display": "Aspirin",
        "synonyms": ("acetylsalicylic acid", "aspirin"),
        "codes": {"RXNORM": "1191"},
    },
    {
        "concept_id": "atorvastatin",
        "display": "Atorvastatin",
        "synonyms": ("atorvastatin", "lipitor"),
        "codes": {"RXNORM": "83367"},
    },
    {
        "concept_id": "amoxicillin",
        "display": "Amoxicillin",
        "synonyms": ("amoxicillin",),
        "codes": {"RXNORM": "723"},
    },
    {
        "concept_id": "acetaminophen",
        "display": "Acetaminophen",
        "synonyms": ("acetaminophen", "paracetamol", "tylenol"),
        "codes": {"RXNORM": "161"},
    },
    {
        "concept_id": "loratadine",
        "display": "Loratadine",
        "synonyms": ("loratadine", "claritin"),
        "codes": {"RXNORM": "28889"},
    },
    {
        "concept_id": "omeprazole",
        "display": "Omeprazole",
        "synonyms": ("omeprazole", "prilosec"),
        "codes": {"RXNORM": "7646"},
    },
    {
        "concept_id": "losartan",
        "display": "Losartan",
        "synonyms": ("losartan", "cozaar"),
        "codes": {"RXNORM": "52175"},
    },
)


def _synonym_pattern(synonym: str) -> re.Pattern[str]:
    phrase = re.escape(synonym.strip())
    phrase = re.sub(r"\\ +", r"\\s+", phrase)
    return re.compile(rf"(?<![A-Za-z0-9]){phrase}(?![A-Za-z0-9])", re.IGNORECASE)


_DICTIONARY_PATTERNS: tuple[tuple[dict[str, Any], str, re.Pattern[str]], ...] = tuple(
    (concept, synonym, _synonym_pattern(synonym))
    for concept in _MEDICAL_CONCEPTS
    for synonym in concept["synonyms"]
)


# ---------------------------------------------------------------------------
# Optional lazy SapBERT hook
# ---------------------------------------------------------------------------
def _load_sapbert_model(model_name: str = DEFAULT_SAPBERT_MODEL) -> Any:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except Exception as exc:
        raise CodeLinkingError(
            "enable_neural=True requires 'sentence-transformers' and access to "
            f"{model_name!r}; leave enable_neural=False on CPU-only setups."
        ) from exc
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise CodeLinkingError(
            f"Could not load SapBERT bi-encoder {model_name!r}: {exc}"
        ) from exc


def _normalize_vector(raw_vector: Any) -> tuple[float, ...]:
    if hasattr(raw_vector, "tolist"):
        raw_vector = raw_vector.tolist()
    try:
        values = [float(value) for value in raw_vector]
    except TypeError as exc:
        raise CodeLinkingError("Bi-encoder returned an invalid vector.") from exc
    if not values or any(not math.isfinite(value) for value in values):
        raise CodeLinkingError("Bi-encoder returned an empty/non-finite vector.")
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0.0:
        return tuple(0.0 for _ in values)
    return tuple(value / norm for value in values)


def _encode_sentences(model: Any, texts: Sequence[str]) -> list[tuple[float, ...]]:
    if not texts:
        return []
    encode = getattr(model, "encode", None)
    if not callable(encode):
        raise CodeLinkingError("Neural bi-encoder does not expose encode().")
    try:
        try:
            raw = encode(list(texts), normalize_embeddings=True)
        except TypeError:
            raw = encode(list(texts))
    except CodeLinkingError:
        raise
    except Exception as exc:
        raise CodeLinkingError(f"Bi-encoder encoding failed: {exc}") from exc
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    try:
        rows = list(raw)
    except TypeError as exc:
        raise CodeLinkingError("Bi-encoder encode() did not return vectors.") from exc
    if len(rows) != len(texts):
        raise CodeLinkingError("Bi-encoder returned a different number of vectors.")
    return [_normalize_vector(row) for row in rows]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _neural_similarities(
    pairs: Sequence[tuple[str, str]],
    *,
    neural_model: Any | None,
    neural_scorer: Callable[[str, str], float] | None,
) -> list[float]:
    if not pairs:
        return []
    if neural_scorer is not None:
        similarities = []
        for mention, display in pairs:
            try:
                value = float(neural_scorer(mention, display))
            except Exception as exc:
                raise CodeLinkingError(f"Neural scorer failed: {exc}") from exc
            if not math.isfinite(value):
                raise CodeLinkingError("Neural scorer returned a non-finite value.")
            similarities.append(max(0.0, min(1.0, value)))
        return similarities

    model = neural_model if neural_model is not None else _load_sapbert_model()
    mentions = sorted({mention for mention, _ in pairs})
    displays = sorted({display for _, display in pairs})
    mention_vectors = _encode_sentences(model, mentions)
    display_vectors = _encode_sentences(model, displays)
    mention_map = dict(zip(mentions, mention_vectors))
    display_map = dict(zip(displays, display_vectors))
    similarities = []
    for mention, display in pairs:
        cosine = _dot(mention_map[mention], display_map[display])
        similarities.append(max(0.0, min(1.0, cosine)))
    return similarities


# ---------------------------------------------------------------------------
# Code linking
# ---------------------------------------------------------------------------
def _concept_score(synonym: str) -> float:
    # Longer/more specific synonym phrases get a small deterministic boost.
    return 0.90 + min(0.09, 0.003 * len(synonym))


def _select_non_overlapping_matches(
    records: list[tuple[int, int, int, dict[str, Any], str]],
) -> list[tuple[int, int, int, dict[str, Any], str]]:
    """Resolve overlapping dictionary mentions by longest match, then earliest."""

    ordered = sorted(
        records,
        key=lambda item: (
            -(item[2] - item[1]),
            item[1],
            item[2],
            item[0],
            item[3]["concept_id"],
            item[4],
        ),
    )
    selected: list[tuple[int, int, int, dict[str, Any], str]] = []
    for candidate in ordered:
        chunk_index, start, end = candidate[0], candidate[1], candidate[2]
        overlaps = any(
            existing[0] == chunk_index
            and not (end <= existing[1] or start >= existing[2])
            for existing in selected
        )
        if not overlaps:
            selected.append(candidate)
    return sorted(selected, key=lambda item: (item[0], item[1], item[2]))


def link_codes(
    chunks: Sequence[DocChunk] | DocChunk,
    profile: str | None = None,
    k: int = DEFAULT_TOP_K,
    *,
    top_k: int | None = None,
    enable_neural: bool = False,
    neural_model: Any | None = None,
    neural_scorer: Callable[[str, str], float] | None = None,
) -> list[CodeCandidate]:
    """Return top-k deterministic code candidates with exact chunk provenance.

    ``profile`` defaults to ``config.CODING_PROFILE``. ``char_span`` offsets are
    relative to the containing ``DocChunk.text`` so
    ``chunk.text[start:end]`` returns the exact matched mention/code.
    """

    chunk_list = [chunks] if isinstance(chunks, DocChunk) else list(chunks)
    resolved_profile, system_map = _resolve_profile(profile)
    allowed_systems = set(system_map.values())
    del resolved_profile  # profile label is only needed for validation/logging

    if top_k is not None:
        k = top_k
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k/top_k must be a positive integer.")

    records: list[dict[str, Any]] = []
    for chunk_index, chunk in enumerate(chunk_list):
        text = chunk.text

        dictionary_matches: list[tuple[int, int, int, dict[str, Any], str]] = []
        for concept, synonym, pattern in _DICTIONARY_PATTERNS:
            if not any(
                system in allowed_systems and code
                for system, code in concept["codes"].items()
            ):
                continue
            for match in pattern.finditer(text):
                dictionary_matches.append(
                    (
                        chunk_index,
                        match.start(),
                        match.end(),
                        concept,
                        text[match.start() : match.end()],
                    )
                )

        for chunk_i, start, end, concept, mention in _select_non_overlapping_matches(
            dictionary_matches
        ):
            for system, code in concept["codes"].items():
                if system not in allowed_systems or not code:
                    continue
                if not is_valid_code_format(system, code):
                    continue
                records.append(
                    {
                        "chunk_index": chunk_i,
                        "chunk_id": chunk.chunk_id,
                        "page_no": chunk.page_no,
                        "system": system,
                        "code": code,
                        "display": concept["display"],
                        "score": _concept_score(mention),
                        "mention": mention,
                        "char_span": (start, end),
                        "source": "dictionary",
                    }
                )

        def add_regex_candidates(
            regex: re.Pattern[str],
            system: str,
            validator: Callable[[str], bool],
            display_prefix: str,
        ) -> None:
            if system not in allowed_systems:
                return
            for match in regex.finditer(text):
                code = match.group(1)
                if not validator(code):
                    continue
                records.append(
                    {
                        "chunk_index": chunk_index,
                        "chunk_id": chunk.chunk_id,
                        "page_no": chunk.page_no,
                        "system": system,
                        "code": code,
                        "display": f"{display_prefix} {code}",
                        "score": 1.0,
                        "mention": code,
                        "char_span": (match.start(1), match.end(1)),
                        "source": "regex",
                    }
                )

        add_regex_candidates(
            _ICD10_IN_TEXT_RE, "ICD10", is_valid_icd10, "ICD-10 code"
        )
        add_regex_candidates(_CPT_IN_TEXT_RE, "CPT", is_valid_cpt, "CPT code")
        add_regex_candidates(
            _HBP_IN_TEXT_RE, "HBP", is_valid_hbp_package, "HBP package code"
        )

    # De-duplicate identical (source chunk, span, system, code) candidates,
    # retaining the highest score deterministically.
    deduped: dict[tuple[str, tuple[int, int], str, str], dict[str, Any]] = {}
    for record in records:
        key = (
            record["chunk_id"],
            record["char_span"],
            record["system"],
            record["code"],
        )
        existing = deduped.get(key)
        if existing is None or record["score"] > existing["score"]:
            deduped[key] = record

    ordered_records = sorted(
        deduped.values(),
        key=lambda item: (
            -item["score"],
            item["chunk_index"],
            item["char_span"][0],
            item["char_span"][1],
            item["system"],
            item["code"],
        ),
    )

    if enable_neural and ordered_records:
        similarities = _neural_similarities(
            [(item["mention"], item["display"]) for item in ordered_records],
            neural_model=neural_model,
            neural_scorer=neural_scorer,
        )
        for item, similarity in zip(ordered_records, similarities):
            # Blend deterministic lexical confidence with bi-encoder similarity.
            item["score"] = max(0.0, min(1.0, 0.7 * item["score"] + 0.3 * similarity))
        ordered_records.sort(
            key=lambda item: (
                -item["score"],
                item["chunk_index"],
                item["char_span"][0],
                item["char_span"][1],
                item["system"],
                item["code"],
            )
        )

    candidates: list[CodeCandidate] = []
    for item in ordered_records[:k]:
        candidates.append(
            CodeCandidate(
                system=item["system"],
                code=item["code"],
                display=item["display"],
                score=float(item["score"]),
                source_chunk_id=item["chunk_id"],
                char_span=item["char_span"],
            )
        )
    return candidates


def apply_coder_override(
    candidates: Sequence[CodeCandidate],
    confirmed_code: str,
    system: str,
) -> list[CodeCandidate]:
    """Return candidates with a human-confirmed code forced to the top.

    The confirmed code receives score ``1.0`` so it always outranks automated
    suggestions. Existing suggestions for the same code are collapsed, and
    conflicting suggestions for the same system/source span are removed.
    """

    if not isinstance(confirmed_code, str) or not confirmed_code.strip():
        raise ValueError("confirmed_code must be a non-empty string.")
    normalized_system = normalize_code_system(system)
    code = confirmed_code.strip()
    if not is_valid_code_format(normalized_system, code):
        raise ValueError(
            f"confirmed_code {code!r} is not valid for system {normalized_system}."
        )

    candidate_list = list(candidates)
    exact_match: CodeCandidate | None = None
    same_system: CodeCandidate | None = None
    for candidate in candidate_list:
        if candidate.system == normalized_system:
            if same_system is None:
                same_system = candidate
            if candidate.code.upper() == code.upper():
                exact_match = candidate
                break

    provenance_source = exact_match or same_system
    display = (
        exact_match.display
        if exact_match is not None
        else f"Coder-confirmed {normalized_system} {code}"
    )
    override = CodeCandidate(
        system=normalized_system,
        code=code,
        display=display,
        score=1.0,
        source_chunk_id=(
            provenance_source.source_chunk_id if provenance_source is not None else None
        ),
        char_span=(
            provenance_source.char_span if provenance_source is not None else None
        ),
    )

    filtered: list[CodeCandidate] = []
    for candidate in candidate_list:
        if candidate.system != normalized_system:
            filtered.append(candidate)
            continue
        if candidate.code.upper() == code.upper():
            continue
        if (
            override.source_chunk_id is not None
            and override.char_span is not None
            and candidate.source_chunk_id == override.source_chunk_id
            and candidate.char_span == override.char_span
        ):
            continue
        filtered.append(candidate)

    return [override, *filtered]


# ---------------------------------------------------------------------------
# Drug normalization / openFDA label lookup
# ---------------------------------------------------------------------------
def _clean_drug_name(drug_name: str) -> str:
    if not isinstance(drug_name, str) or not drug_name.strip():
        raise ValueError("drug_name must be a non-empty string.")
    return " ".join(drug_name.strip().split())


def _lookup_key(drug_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", drug_name.casefold()).strip()


def _truncate_snippet(text: str, max_length: int = 450) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_length:
        return collapsed
    return collapsed[: max_length - 3].rstrip() + "..."


def _rxnav_approximate_url(drug_name: str) -> str:
    return f"{RXN_APPROXIMATE_URL}?term={quote_plus(drug_name)}&maxEntries=1"


def openfda_label_url(drug_name: str) -> str:
    """Build the exact openFDA generic-name label query URL."""

    cleaned = _clean_drug_name(drug_name)
    return OPENFDA_LABEL_QUERY_TEMPLATE.format(drug=quote(cleaned, safe=""))


def _http_get_json(
    url: str,
    *,
    timeout: float,
    params: Mapping[str, Any] | None = None,
) -> Any:
    try:
        import httpx  # type: ignore[import-not-found]
    except Exception as exc:
        raise DrugLookupUnavailable("httpx is not installed") from exc
    try:
        response = httpx.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        raise DrugLookupUnavailable(str(exc)) from exc


# Small deterministic offline fixture used by tests and offline deployments.
_OFFLINE_DRUG_FIXTURES: dict[str, dict[str, Any]] = {
    "warfarin": {
        "rxcui": "11289",
        "name": "warfarin",
        "aliases": ("coumadin", "warfarin sodium", "jantoven"),
        "classes": ("anticoagulant",),
        "boxed_warning": (
            "WARNING: BLEEDING RISK. Warfarin can cause major or fatal bleeding. "
            "Perform regular monitoring of INR in all treated patients."
        ),
        "warnings": (
            "Bleeding risk is increased with concomitant medications that affect "
            "hemostasis or platelet function."
        ),
        "drug_interactions": (
            "Concomitant NSAIDs, aspirin, or other anticoagulants increase the "
            "risk of serious gastrointestinal and systemic bleeding."
        ),
    },
    "ibuprofen": {
        "rxcui": "5640",
        "name": "ibuprofen",
        "aliases": ("advil", "brufen", "motrin", "nurofen"),
        "classes": ("nsaid",),
        "boxed_warning": (
            "WARNING: CARDIOVASCULAR AND GASTROINTESTINAL RISK. NSAIDs increase "
            "the risk of serious cardiovascular thrombotic events and GI bleeding."
        ),
        "warnings": (
            "Use the lowest effective dose for the shortest duration consistent "
            "with individual treatment goals."
        ),
        "drug_interactions": (
            "Anticoagulants and antiplatelet agents increase the risk of bleeding "
            "when used with ibuprofen."
        ),
    },
    "aspirin": {
        "rxcui": "1191",
        "name": "aspirin",
        "aliases": ("acetylsalicylic acid", "asa"),
        "classes": ("antiplatelet",),
        "boxed_warning": "",
        "warnings": "May increase bleeding risk when combined with anticoagulants.",
        "drug_interactions": "Concomitant anticoagulants increase bleeding risk.",
    },
    "acetaminophen": {
        "rxcui": "161",
        "name": "acetaminophen",
        "aliases": ("paracetamol", "tylenol"),
        "classes": ("analgesic",),
        "boxed_warning": "",
        "warnings": "Hepatotoxicity risk with excessive doses or alcohol use.",
        "drug_interactions": "",
    },
    "metformin": {
        "rxcui": "6809",
        "name": "metformin",
        "aliases": ("metformin hydrochloride", "glucophage"),
        "classes": ("antidiabetic",),
        "boxed_warning": "",
        "warnings": "Rare lactic acidosis risk; review renal function.",
        "drug_interactions": "",
    },
    "atorvastatin": {
        "rxcui": "83367",
        "name": "atorvastatin",
        "aliases": ("lipitor",),
        "classes": ("statin",),
        "boxed_warning": "",
        "warnings": "Monitor for myopathy and liver enzyme elevations.",
        "drug_interactions": "",
    },
    "loratadine": {
        "rxcui": "28889",
        "name": "loratadine",
        "aliases": ("claritin",),
        "classes": ("antihistamine",),
        "boxed_warning": "",
        "warnings": "",
        "drug_interactions": "",
    },
    "omeprazole": {
        "rxcui": "7646",
        "name": "omeprazole",
        "aliases": ("prilosec",),
        "classes": ("proton_pump_inhibitor",),
        "boxed_warning": "",
        "warnings": "",
        "drug_interactions": "",
    },
    "amoxicillin": {
        "rxcui": "723",
        "name": "amoxicillin",
        "aliases": (),
        "classes": ("antibiotic",),
        "boxed_warning": "",
        "warnings": "",
        "drug_interactions": "",
    },
    "losartan": {
        "rxcui": "52175",
        "name": "losartan",
        "aliases": ("cozaar",),
        "classes": ("arb",),
        "boxed_warning": "",
        "warnings": "Avoid use in pregnancy.",
        "drug_interactions": "",
    },
}

_DRUG_ALIAS_TO_KEY: dict[str, str] = {}
for _canonical_key, _fixture in _OFFLINE_DRUG_FIXTURES.items():
    _DRUG_ALIAS_TO_KEY[_lookup_key(_canonical_key)] = _canonical_key
    _DRUG_ALIAS_TO_KEY[_lookup_key(_fixture["name"])] = _canonical_key
    for _alias in _fixture["aliases"]:
        _DRUG_ALIAS_TO_KEY[_lookup_key(_alias)] = _canonical_key

# Generic class knowledge used for severe pair checks in both live/offline mode.
_DRUG_CLASS_MAP: dict[str, set[str]] = {
    "warfarin": {"anticoagulant"},
    "coumadin": {"anticoagulant"},
    "apixaban": {"anticoagulant"},
    "rivaroxaban": {"anticoagulant"},
    "dabigatran": {"anticoagulant"},
    "edoxaban": {"anticoagulant"},
    "enoxaparin": {"anticoagulant"},
    "heparin": {"anticoagulant"},
    "ibuprofen": {"nsaid"},
    "naproxen": {"nsaid"},
    "diclofenac": {"nsaid"},
    "indomethacin": {"nsaid"},
    "ketorolac": {"nsaid"},
    "meloxicam": {"nsaid"},
    "celecoxib": {"nsaid"},
    "aspirin": {"antiplatelet"},
    "clopidogrel": {"antiplatelet"},
    "ticagrelor": {"antiplatelet"},
    "prasugrel": {"antiplatelet"},
}
for _key, _fixture in _OFFLINE_DRUG_FIXTURES.items():
    _DRUG_CLASS_MAP.setdefault(_key, set(_fixture.get("classes", ())))


def _drug_classes(normalized_name: str) -> set[str]:
    key = _lookup_key(normalized_name)
    classes = set(_DRUG_CLASS_MAP.get(key, set()))
    canonical = _DRUG_ALIAS_TO_KEY.get(key)
    if canonical is not None:
        classes.update(_OFFLINE_DRUG_FIXTURES[canonical].get("classes", ()))
    return classes


def _normalize_from_fixture(
    drug_name: str,
    *,
    offline: bool,
    warning: str | None = None,
    fallback_used: bool = False,
) -> dict[str, Any]:
    key = _DRUG_ALIAS_TO_KEY.get(_lookup_key(drug_name))
    if key is None:
        return {
            "input": drug_name,
            "normalized_name": drug_name,
            "rxcui": None,
            "classes": [],
            "found": False,
            "source": "offline_fixture" if offline else "offline_fallback_fixture",
            "offline": offline,
            "fallback_used": True,
            "warning": warning
            or f"Offline drug fixture has no entry for {drug_name!r}.",
            "query_urls": [],
        }
    fixture = _OFFLINE_DRUG_FIXTURES[key]
    return {
        "input": drug_name,
        "normalized_name": fixture["name"],
        "rxcui": fixture["rxcui"],
        "classes": sorted(fixture.get("classes", ())),
        "found": True,
        "source": "offline_fixture" if offline else "offline_fallback_fixture",
        "offline": offline,
        "fallback_used": fallback_used,
        "warning": warning,
        "query_urls": [],
    }


def _first_rxnav_candidate(payload: Any) -> tuple[str | None, str | None]:
    if not isinstance(payload, Mapping):
        return None, None
    group = payload.get("approximationGroup")
    if not isinstance(group, list) or not group:
        return None, None
    first_group = group[0]
    if not isinstance(first_group, Mapping):
        return None, None
    candidates = first_group.get("candidate")
    if not isinstance(candidates, list) or not candidates:
        return None, None
    first = candidates[0]
    if not isinstance(first, Mapping):
        return None, None
    rxcui = first.get("rxcui")
    name = first.get("name")
    return (
        str(rxcui).strip() if rxcui is not None else None,
        str(name).strip() if name is not None else None,
    )


def _normalize_live(drug_name: str, *, timeout: float) -> dict[str, Any]:
    approximate_url = _rxnav_approximate_url(drug_name)
    payload = _http_get_json(
        RXN_APPROXIMATE_URL,
        timeout=timeout,
        params={"term": drug_name, "maxEntries": 1},
    )
    rxcui, candidate_name = _first_rxnav_candidate(payload)
    if not rxcui:
        raise DrugLookupUnavailable(
            f"RxNav returned no approximate match for {drug_name!r}."
        )

    properties_url = RXN_PROPERTIES_URL.format(rxcui=rxcui)
    properties_payload = _http_get_json(properties_url, timeout=timeout)
    canonical_name = candidate_name or drug_name
    if isinstance(properties_payload, Mapping):
        properties = properties_payload.get("properties")
        if isinstance(properties, Mapping):
            name = properties.get("name")
            if isinstance(name, str) and name.strip():
                canonical_name = name.strip()

    return {
        "input": drug_name,
        "normalized_name": canonical_name,
        "rxcui": rxcui,
        "classes": sorted(_drug_classes(canonical_name)),
        "found": True,
        "source": "rxnav",
        "offline": False,
        "fallback_used": False,
        "warning": None,
        "query_urls": [approximate_url, properties_url],
    }


def normalize_drug_name(
    drug_name: str,
    *,
    offline_mode: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    """Normalize a drug name through RxNav with deterministic offline fallback."""

    cleaned = _clean_drug_name(drug_name)
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    if not offline_mode:
        try:
            return _normalize_live(cleaned, timeout=timeout)
        except Exception as exc:
            warning = (
                f"RxNav lookup failed for {cleaned!r} ({exc}); using deterministic "
                "offline fallback."
            )
            logger.warning(warning)
            return _normalize_from_fixture(
                cleaned,
                offline=False,
                warning=warning,
                fallback_used=True,
            )

    return _normalize_from_fixture(cleaned, offline=True)


def _empty_label(
    drug_name: str,
    *,
    offline: bool,
    source: str,
    warning: str | None = None,
    fallback_used: bool = False,
) -> dict[str, Any]:
    return {
        "drug": drug_name,
        "query_url": openfda_label_url(drug_name),
        "found": False,
        "boxed_warning": False,
        "boxed_warning_text": "",
        "warnings_text": "",
        "drug_interactions_text": "",
        "snippet": "",
        "source": source,
        "offline": offline,
        "fallback_used": fallback_used,
        "warning": warning,
    }


def _label_from_fixture(
    drug_name: str,
    *,
    offline: bool,
    warning: str | None = None,
    fallback_used: bool = False,
) -> dict[str, Any]:
    key = _DRUG_ALIAS_TO_KEY.get(_lookup_key(drug_name))
    if key is None:
        return _empty_label(
            drug_name,
            offline=offline,
            source="offline_fixture" if offline else "offline_fallback_fixture",
            warning=warning
            or f"Offline openFDA fixture has no label for {drug_name!r}.",
            fallback_used=True,
        )
    fixture = _OFFLINE_DRUG_FIXTURES[key]
    boxed_text = str(fixture.get("boxed_warning", "") or "")
    warnings_text = str(fixture.get("warnings", "") or "")
    interactions_text = str(fixture.get("drug_interactions", "") or "")
    snippet_source = boxed_text or warnings_text or interactions_text
    return {
        "drug": drug_name,
        "query_url": openfda_label_url(drug_name),
        "found": True,
        "boxed_warning": bool(boxed_text.strip()),
        "boxed_warning_text": boxed_text,
        "warnings_text": warnings_text,
        "drug_interactions_text": interactions_text,
        "snippet": _truncate_snippet(snippet_source),
        "source": "offline_fixture" if offline else "offline_fallback_fixture",
        "offline": offline,
        "fallback_used": fallback_used,
        "warning": warning,
    }


def _join_label_field(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value if item is not None).strip()
    return str(value).strip()


def _label_from_payload(
    drug_name: str, payload: Any
) -> dict[str, Any]:
    query_url = openfda_label_url(drug_name)
    if not isinstance(payload, Mapping):
        return _empty_label(
            drug_name,
            offline=False,
            source="openfda",
            warning="openFDA returned a non-JSON-object response.",
        )
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return _empty_label(
            drug_name,
            offline=False,
            source="openfda",
            warning=f"openFDA returned no label result for {drug_name!r}.",
        )
    record = results[0]
    if not isinstance(record, Mapping):
        return _empty_label(
            drug_name,
            offline=False,
            source="openfda",
            warning="openFDA label record is not an object.",
        )
    boxed_text = _join_label_field(record, "boxed_warning")
    warnings_text = _join_label_field(record, "warnings")
    interactions_text = _join_label_field(record, "drug_interactions")
    snippet_source = boxed_text or warnings_text or interactions_text
    return {
        "drug": drug_name,
        "query_url": query_url,
        "found": True,
        "boxed_warning": bool(boxed_text),
        "boxed_warning_text": boxed_text,
        "warnings_text": warnings_text,
        "drug_interactions_text": interactions_text,
        "snippet": _truncate_snippet(snippet_source),
        "source": "openfda",
        "offline": False,
        "fallback_used": False,
        "warning": None,
    }


def fetch_openfda_label(
    drug_name: str,
    *,
    offline_mode: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    """Fetch openFDA label warnings with exact query URL + snippet provenance."""

    cleaned = _clean_drug_name(drug_name)
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    if not offline_mode:
        url = openfda_label_url(cleaned)
        try:
            payload = _http_get_json(url, timeout=timeout)
            return _label_from_payload(cleaned, payload)
        except Exception as exc:
            warning = (
                f"openFDA lookup failed for {cleaned!r} ({exc}); using "
                "deterministic offline fallback."
            )
            logger.warning(warning)
            return _label_from_fixture(
                cleaned,
                offline=False,
                warning=warning,
                fallback_used=True,
            )

    return _label_from_fixture(cleaned, offline=True)


# ---------------------------------------------------------------------------
# Severe drug flag assembly
# ---------------------------------------------------------------------------
def _base_flag(flag_type: str, severity: str) -> dict[str, Any]:
    return {
        "type": flag_type,
        "severity": severity,
        "decision_support_only": True,
        "disclaimer": DRUG_DISCLAIMER,
    }


def _label_provenance(label: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source": label.get("source"),
        "query_url": label.get("query_url"),
        "snippet": label.get("snippet"),
    }


def _severe_pair_reason(
    classes_a: set[str], classes_b: set[str]
) -> tuple[str, list[str]] | None:
    if ("anticoagulant" in classes_a and "nsaid" in classes_b) or (
        "nsaid" in classes_a and "anticoagulant" in classes_b
    ):
        return (
            "Anticoagulant + NSAID combination increases serious bleeding risk.",
            ["anticoagulant", "nsaid"],
        )
    if ("anticoagulant" in classes_a and "antiplatelet" in classes_b) or (
        "antiplatelet" in classes_a and "anticoagulant" in classes_b
    ):
        return (
            "Anticoagulant + antiplatelet combination increases serious bleeding risk.",
            ["anticoagulant", "antiplatelet"],
        )
    return None


def check_drug_safety(
    drug_names: str | Sequence[str],
    *,
    offline_mode: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> dict[str, Any]:
    """Normalize drugs, fetch labels, and count severe decision-support flags."""

    if isinstance(drug_names, str):
        raw_names = [drug_names]
    else:
        raw_names = list(drug_names)

    normalized_drugs: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []

    seen_keys: set[str] = set()
    for raw_name in raw_names:
        normalized = normalize_drug_name(
            raw_name, offline_mode=offline_mode, timeout=timeout
        )
        name_key = _lookup_key(normalized["normalized_name"])
        if name_key in seen_keys:
            continue
        seen_keys.add(name_key)
        normalized_drugs.append(normalized)

        label = fetch_openfda_label(
            normalized["normalized_name"],
            offline_mode=offline_mode,
            timeout=timeout,
        )
        labels.append(label)

        if not normalized.get("found") and normalized.get("warning"):
            flag = _base_flag("drug_normalization_fallback", "warning")
            flag.update(
                {
                    "drug": normalized["normalized_name"],
                    "message": normalized["warning"],
                    "provenance": {
                        "source": normalized.get("source"),
                        "query_urls": normalized.get("query_urls", []),
                    },
                }
            )
            flags.append(flag)

        if label.get("boxed_warning"):
            flag = _base_flag("boxed_warning", "severe")
            flag.update(
                {
                    "drug": normalized["normalized_name"],
                    "message": (
                        f"openFDA boxed warning present for "
                        f"{normalized['normalized_name']}."
                    ),
                    "provenance": _label_provenance(label),
                }
            )
            flags.append(flag)
        elif label.get("warnings_text"):
            flag = _base_flag("label_warning", "warning")
            flag.update(
                {
                    "drug": normalized["normalized_name"],
                    "message": (
                        f"openFDA label warning present for "
                        f"{normalized['normalized_name']}."
                    ),
                    "provenance": _label_provenance(label),
                }
            )
            flags.append(flag)

    # Evaluate every unique drug pair for severe class interactions.
    label_by_name = {
        _lookup_key(label["drug"]): label for label in labels
    }
    for index_a in range(len(normalized_drugs)):
        name_a = normalized_drugs[index_a]["normalized_name"]
        classes_a = _drug_classes(name_a)
        for index_b in range(index_a + 1, len(normalized_drugs)):
            name_b = normalized_drugs[index_b]["normalized_name"]
            classes_b = _drug_classes(name_b)
            pair = _severe_pair_reason(classes_a, classes_b)
            if pair is None:
                continue
            message, interacting_classes = pair
            label_a = label_by_name.get(_lookup_key(name_a))
            label_b = label_by_name.get(_lookup_key(name_b))
            provenance_labels = []
            for name, label in ((name_a, label_a), (name_b, label_b)):
                if label is None:
                    provenance_labels.append(
                        {"drug": name, "query_url": None, "snippet": ""}
                    )
                else:
                    provenance_labels.append(
                        {
                            "drug": name,
                            "query_url": label.get("query_url"),
                            "snippet": label.get("snippet"),
                        }
                    )
            flag = _base_flag("severe_drug_interaction", "severe")
            flag.update(
                {
                    "drugs": [name_a, name_b],
                    "interacting_classes": interacting_classes,
                    "message": message,
                    "provenance": {
                        "source": "RxNav/openFDA",
                        "labels": provenance_labels,
                    },
                }
            )
            flags.append(flag)

    severe_count = sum(1 for flag in flags if flag.get("severity") == "severe")
    return {
        "drugs": normalized_drugs,
        "labels": labels,
        "drug_flags": flags,
        "drug_severe_flag_count": severe_count,
        "decision_support_only": True,
        "disclaimer": DRUG_DISCLAIMER,
        "offline_mode": offline_mode,
    }


# Common aliases / ergonomic names for callers across stages.
extract_code_candidates = link_codes
link_code_candidates = link_codes
normalize_drug = normalize_drug_name
fetch_drug_label = fetch_openfda_label
check_drug_warnings = check_drug_safety
check_drugs = check_drug_safety


__all__ = [
    "CPT_PATTERN",
    "DEFAULT_HTTP_TIMEOUT",
    "DEFAULT_SAPBERT_MODEL",
    "DEFAULT_TOP_K",
    "DRUG_DISCLAIMER",
    "HBP_PACKAGE_PATTERN",
    "ICD10_PATTERN",
    "OPENFDA_LABEL_QUERY_TEMPLATE",
    "OPENFDA_LABEL_URL",
    "RXN_APPROXIMATE_URL",
    "RXN_PROPERTIES_URL",
    "VALID_CODE_SYSTEMS",
    "CodeLinkingError",
    "DrugLookupUnavailable",
    "apply_coder_override",
    "check_drug_safety",
    "check_drug_warnings",
    "check_drugs",
    "extract_code_candidates",
    "fetch_drug_label",
    "fetch_openfda_label",
    "is_valid_code_format",
    "is_valid_cpt",
    "is_valid_hbp_package",
    "is_valid_icd10",
    "link_code_candidates",
    "link_codes",
    "normalize_code_system",
    "normalize_drug",
    "normalize_drug_name",
    "openfda_label_url",
]
