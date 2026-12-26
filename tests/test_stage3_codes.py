"""Stage 3 verification tests for code linking and offline drug safety checks."""

from __future__ import annotations

import hashlib

import pytest

import mediclaim_ml.code_and_drug_linker as linker
from mediclaim_ml.schemas import CodeCandidate, DocChunk


def _chunk(
    text: str,
    *,
    chunk_id: str = "POL-P1-0000",
    page_no: int = 1,
    char_start: int = 0,
) -> DocChunk:
    return DocChunk(
        chunk_id=chunk_id,
        page_no=page_no,
        text=text,
        char_start=char_start,
        char_end=char_start + len(text),
        bbox={"x0": 0.0, "top": 0.0, "x1": 612.0, "bottom": 792.0},
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )


def test_icd10_and_cpt_regex_validation():
    for code in ("E11.9", "I10", "S72.001A", "A00", "M17.9"):
        assert linker.is_valid_icd10(code), code

    for code in ("U07.1", "E1.9", "E11.99999", "e11.9", "123", "", "E11.9\n"):
        assert not linker.is_valid_icd10(code), code

    for code in ("99213", "00000", "99999", "44970"):
        assert linker.is_valid_cpt(code), code

    for code in ("9921", "992134", "9921A", "ABCDE", "", " 99213"):
        assert not linker.is_valid_cpt(code), code

    assert linker.is_valid_code_format("ICD-10", "E11.9")
    assert linker.is_valid_code_format("CPT", "99213")
    assert not linker.is_valid_code_format("ICD10", "U07.1")
    assert not linker.is_valid_code_format("CPT", "1234")
    assert linker.is_valid_code_format("HBP", "HBP-CAT-001")
    assert not linker.is_valid_code_format("HBP", "CAT-001")

    assert linker.normalize_code_system("ICD-10") == "ICD10"
    assert linker.normalize_code_system("RxNorm") == "RXNORM"
    assert linker.normalize_code_system("SNOMED-CT") == "SNOMED_CT"
    with pytest.raises(ValueError):
        linker.normalize_code_system("LOINC")


def test_code_linking_preserves_exact_chunk_offsets_and_spans():
    text = (
        "Diagnosis: E11.9 (type 2 diabetes mellitus). "
        "Procedure: CPT 99213 office visit; prior cataract surgery."
    )
    chunk = _chunk(text, chunk_id="NOTE-P3-0002", page_no=3, char_start=500)

    candidates = linker.link_codes(
        [chunk], profile="US_BENCHMARK", k=20, enable_neural=False
    )

    assert candidates
    assert all(isinstance(candidate, CodeCandidate) for candidate in candidates)
    assert all(candidate.source_chunk_id == chunk.chunk_id for candidate in candidates)
    assert all(
        0 <= candidate.char_span[0] < candidate.char_span[1] <= len(chunk.text)
        for candidate in candidates
    )
    assert all(0.0 < candidate.score <= 1.0 for candidate in candidates)
    assert [candidate.score for candidate in candidates] == sorted(
        (candidate.score for candidate in candidates), reverse=True
    )

    explicit_icd = [
        candidate
        for candidate in candidates
        if candidate.system == "ICD10"
        and candidate.code == "E11.9"
        and chunk.text[candidate.char_span[0] : candidate.char_span[1]] == "E11.9"
    ]
    assert len(explicit_icd) == 1
    assert explicit_icd[0].score == pytest.approx(1.0)
    assert explicit_icd[0].char_span == (text.index("E11.9"), text.index("E11.9") + 5)

    explicit_cpt = [
        candidate
        for candidate in candidates
        if candidate.system == "CPT"
        and candidate.code == "99213"
        and chunk.text[candidate.char_span[0] : candidate.char_span[1]] == "99213"
    ]
    assert len(explicit_cpt) == 1
    assert explicit_cpt[0].char_span == (text.index("99213"), text.index("99213") + 5)

    diabetes_dictionary = [
        candidate
        for candidate in candidates
        if candidate.system == "ICD10"
        and candidate.code == "E11.9"
        and chunk.text[candidate.char_span[0] : candidate.char_span[1]]
        == "type 2 diabetes mellitus"
    ]
    assert len(diabetes_dictionary) == 1
    assert diabetes_dictionary[0].display == "Type 2 diabetes mellitus"
    assert diabetes_dictionary[0].score < 1.0

    office_visit = [
        candidate
        for candidate in candidates
        if candidate.system == "CPT"
        and candidate.code == "99213"
        and chunk.text[candidate.char_span[0] : candidate.char_span[1]] == "office visit"
    ]
    assert len(office_visit) == 1

    # Default returns top-k = 5.
    default_candidates = linker.link_codes([chunk], profile="US_BENCHMARK")
    assert len(default_candidates) == 5
    assert linker.link_codes([chunk], profile="US_BENCHMARK", top_k=2) == (
        default_candidates[:2]
    )


def test_coding_profile_switch_uses_cpt_or_hbp(monkeypatch):
    chunk = _chunk(
        "Patient with type 2 diabetes underwent cataract surgery and was seen "
        "for an office visit."
    )

    us_candidates = linker.link_codes([chunk], profile="US_BENCHMARK", k=30)
    india_candidates = linker.link_codes([chunk], profile="INDIA_NHCX", k=30)

    us_systems = {candidate.system for candidate in us_candidates}
    india_systems = {candidate.system for candidate in india_candidates}

    assert "CPT" in us_systems
    assert "HBP" not in us_systems
    assert any(
        candidate.system == "CPT" and candidate.code == "66984"
        for candidate in us_candidates
    )
    assert any(
        candidate.system == "CPT" and candidate.code == "99213"
        for candidate in us_candidates
    )

    assert "HBP" in india_systems
    assert "CPT" not in india_systems
    assert any(
        candidate.system == "HBP" and candidate.code == "HBP-CAT-001"
        for candidate in india_candidates
    )
    assert any(
        candidate.system == "HBP" and candidate.code == "HBP-OPD-001"
        for candidate in india_candidates
    )

    for candidates in (us_candidates, india_candidates):
        assert any(
            candidate.system == "ICD10" and candidate.code == "E11.9"
            for candidate in candidates
        )
        assert any(
            candidate.system == "SNOMED_CT" and candidate.code == "44054006"
            for candidate in candidates
        )

    # Default profile follows config.CODING_PROFILE.
    monkeypatch.setattr(linker.config, "CODING_PROFILE", "INDIA_NHCX")
    configured = linker.link_codes([chunk], k=30)
    assert any(candidate.system == "HBP" for candidate in configured)
    assert not any(candidate.system == "CPT" for candidate in configured)


def test_apply_coder_override_always_takes_precedence():
    chunk = _chunk(
        "Assessment: E11.9 type 2 diabetes. Office visit CPT 99213."
    )
    candidates = linker.link_codes([chunk], profile="US_BENCHMARK", k=10)
    first_icd = next(candidate for candidate in candidates if candidate.system == "ICD10")

    overridden = linker.apply_coder_override(candidates, "E11.65", "ICD-10")

    assert overridden[0].code == "E11.65"
    assert overridden[0].system == "ICD10"
    assert overridden[0].score == pytest.approx(1.0)
    assert overridden[0].display == "Coder-confirmed ICD10 E11.65"
    assert overridden[0].source_chunk_id == first_icd.source_chunk_id
    assert overridden[0].char_span == first_icd.char_span
    assert not any(
        candidate.system == "ICD10"
        and candidate.source_chunk_id == first_icd.source_chunk_id
        and candidate.char_span == first_icd.char_span
        and candidate.code != "E11.65"
        for candidate in overridden
    )

    confirmed_existing = linker.apply_coder_override(candidates, "99213", "CPT")
    assert confirmed_existing[0].code == "99213"
    assert confirmed_existing[0].system == "CPT"
    assert confirmed_existing[0].score == pytest.approx(1.0)
    assert sum(
        1
        for candidate in confirmed_existing
        if candidate.system == "CPT" and candidate.code == "99213"
    ) == 1

    with pytest.raises(ValueError):
        linker.apply_coder_override(candidates, "U07.1", "ICD10")
    with pytest.raises(ValueError):
        linker.apply_coder_override(candidates, "12345", "UNKNOWN")
    with pytest.raises(ValueError):
        linker.apply_coder_override(candidates, " ", "CPT")


def test_optional_neural_hook_is_lazy_and_can_be_injected(monkeypatch):
    chunk = _chunk("Diagnosis: type 2 diabetes mellitus.")

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("SapBERT must not load when enable_neural=False")

    monkeypatch.setattr(linker, "_load_sapbert_model", fail_if_loaded)
    baseline = linker.link_codes([chunk], profile="US_BENCHMARK", k=5)
    assert baseline

    calls: list[tuple[str, str]] = []

    def fake_scorer(mention: str, display: str) -> float:
        calls.append((mention, display))
        return 1.0

    neural = linker.link_codes(
        [chunk],
        profile="US_BENCHMARK",
        k=5,
        enable_neural=True,
        neural_scorer=fake_scorer,
    )
    assert calls
    assert neural[0].code == baseline[0].code
    assert neural[0].score == pytest.approx(0.7 * baseline[0].score + 0.3)

    class FakeBiEncoder:
        def encode(self, texts, normalize_embeddings=True):
            # Mention and display both mention diabetes, so vectors overlap.
            return [
                [1.0, 1.0 if "diabetes" in text.lower() else 0.0]
                for text in texts
            ]

    with_model = linker.link_codes(
        [chunk],
        profile="US_BENCHMARK",
        k=5,
        enable_neural=True,
        neural_model=FakeBiEncoder(),
    )
    assert with_model
    assert all(0.0 <= candidate.score <= 1.0 for candidate in with_model)


def test_offline_rxnav_normalization_and_unknown_fallback():
    normalized = linker.normalize_drug_name("Coumadin", offline_mode=True)
    assert normalized["normalized_name"] == "warfarin"
    assert normalized["rxcui"] == "11289"
    assert normalized["found"] is True
    assert normalized["offline"] is True
    assert normalized["fallback_used"] is False
    assert "anticoagulant" in normalized["classes"]
    assert normalized["warning"] is None

    unknown = linker.normalize_drug_name("mysterydrug", offline_mode=True)
    assert unknown["normalized_name"] == "mysterydrug"
    assert unknown["rxcui"] is None
    assert unknown["found"] is False
    assert unknown["fallback_used"] is True
    assert unknown["warning"]

    with pytest.raises(ValueError):
        linker.normalize_drug_name("  ", offline_mode=True)
    with pytest.raises(ValueError):
        linker.normalize_drug_name("warfarin", offline_mode=True, timeout=0)


def test_offline_openfda_label_has_exact_query_url_and_snippet():
    label = linker.fetch_openfda_label("warfarin", offline_mode=True)

    assert label["found"] is True
    assert label["boxed_warning"] is True
    assert (
        label["query_url"]
        == 'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"warfarin"&limit=1'
    )
    assert "bleeding" in label["snippet"].lower()
    assert label["offline"] is True
    assert label["source"] == "offline_fixture"

    clean_label = linker.fetch_openfda_label("loratadine", offline_mode=True)
    assert clean_label["found"] is True
    assert clean_label["boxed_warning"] is False
    assert clean_label["snippet"] == ""


def test_offline_drug_safety_negative_case_has_no_severe_flags():
    result = linker.check_drug_safety(["loratadine"], offline_mode=True)

    assert result["drug_severe_flag_count"] == 0
    assert result["drug_flags"] == []
    assert result["decision_support_only"] is True
    assert "NOT a substitute for clinician medication review" in result["disclaimer"]
    assert [drug["normalized_name"] for drug in result["drugs"]] == ["loratadine"]


def test_offline_drug_safety_warfarin_plus_ibuprofen_severe_interaction():
    result = linker.check_drug_safety(["Coumadin", "Advil"], offline_mode=True)

    assert [drug["normalized_name"] for drug in result["drugs"]] == [
        "warfarin",
        "ibuprofen",
    ]
    assert len(result["labels"]) == 2
    assert result["drug_severe_flag_count"] == 3

    severe_flags = [
        flag for flag in result["drug_flags"] if flag["severity"] == "severe"
    ]
    assert len(severe_flags) == 3

    boxed_flags = [flag for flag in severe_flags if flag["type"] == "boxed_warning"]
    assert {flag["drug"] for flag in boxed_flags} == {"warfarin", "ibuprofen"}

    interaction_flags = [
        flag
        for flag in severe_flags
        if flag["type"] == "severe_drug_interaction"
    ]
    assert len(interaction_flags) == 1
    interaction = interaction_flags[0]
    assert set(interaction["drugs"]) == {"warfarin", "ibuprofen"}
    assert interaction["interacting_classes"] == ["anticoagulant", "nsaid"]
    assert "bleeding" in interaction["message"].lower()
    assert interaction["provenance"]["source"] == "RxNav/openFDA"
    assert len(interaction["provenance"]["labels"]) == 2
    assert all(
        entry["query_url"].startswith("https://api.fda.gov/drug/label.json")
        and entry["snippet"]
        for entry in interaction["provenance"]["labels"]
    )

    for flag in result["drug_flags"]:
        assert flag["decision_support_only"] is True
        assert "NOT a substitute for clinician medication review" in flag["disclaimer"]


def test_live_rxnav_and_openfda_use_timeouts_and_parse_payloads(monkeypatch):
    calls: list[tuple[str, float, dict | None]] = []

    def fake_http_get_json(url, *, timeout, params=None):
        calls.append((url, timeout, dict(params) if params else None))
        if url == linker.RXN_APPROXIMATE_URL:
            return {
                "approximationGroup": [
                    {"candidate": [{"rxcui": "11289", "name": "warfarin"}]}
                ]
            }
        if "/rxcui/11289/properties.json" in url:
            return {"properties": {"name": "warfarin", "rxcui": "11289"}}
        if url.startswith(linker.OPENFDA_LABEL_URL):
            return {
                "results": [
                    {
                        "boxed_warning": ["WARNING: BLEEDING RISK."],
                        "warnings": ["Monitor INR closely."],
                        "drug_interactions": ["NSAIDs increase bleeding risk."],
                    }
                ]
            }
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(linker, "_http_get_json", fake_http_get_json)

    normalized = linker.normalize_drug_name(
        "Coumadin", offline_mode=False, timeout=2.5
    )
    assert normalized["source"] == "rxnav"
    assert normalized["normalized_name"] == "warfarin"
    assert normalized["rxcui"] == "11289"
    assert normalized["offline"] is False
    assert normalized["fallback_used"] is False
    assert len(normalized["query_urls"]) == 2
    assert "approximateTerm.json?term=Coumadin" in normalized["query_urls"][0]

    label = linker.fetch_openfda_label("warfarin", offline_mode=False, timeout=2.5)
    assert label["source"] == "openfda"
    assert label["found"] is True
    assert label["boxed_warning"] is True
    assert label["snippet"] == "WARNING: BLEEDING RISK."
    assert (
        label["query_url"]
        == 'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"warfarin"&limit=1'
    )
    assert calls
    assert all(call[1] == pytest.approx(2.5) for call in calls)


def test_unreachable_services_fall_back_gracefully_with_warning(monkeypatch):
    def fail_lookup(*args, **kwargs):
        raise linker.DrugLookupUnavailable("simulated network outage")

    monkeypatch.setattr(linker, "_http_get_json", fail_lookup)

    normalized = linker.normalize_drug_name(
        "warfarin", offline_mode=False, timeout=1.0
    )
    assert normalized["normalized_name"] == "warfarin"
    assert normalized["rxcui"] == "11289"
    assert normalized["found"] is True
    assert normalized["offline"] is False
    assert normalized["fallback_used"] is True
    assert "RxNav lookup failed" in normalized["warning"]

    label = linker.fetch_openfda_label("warfarin", offline_mode=False, timeout=1.0)
    assert label["found"] is True
    assert label["boxed_warning"] is True
    assert label["fallback_used"] is True
    assert label["offline"] is False
    assert "openFDA lookup failed" in label["warning"]
