import type { AdjudicateRequestPayload } from "./types";

/**
 * Clearly labeled Demo Test Inputs that are submitted directly to the real
 * FastAPI POST /adjudicate endpoint. Never used as fake/fallback responses.
 */
export function buildCleanDemoClaimInput(): AdjudicateRequestPayload {
  const suffix = String(Math.floor(1000 + Math.random() * 9000));
  return {
    claim: {
      claim_id: `CLM-DEMO-${suffix}`,
      patient_id: "PAT-2041",
      provider_id: "PRV-ALPHA-01",
      payer_id: "PAYER_A",
      claim_type: "inpatient",
      hospital_tier: "tier_1",
      icd10_code: "J18.9",
      cpt_code: "99223",
      medications: ["amoxicillin"],
      requested_amount: 42000,
      sum_insured_remaining: 500000,
      room_rent_claimed: 4000,
      room_rent_cap: 5000,
      days_since_inception: 420,
      policy_waiting_period_days: 30,
      prior_preauth_count_episode: 0,
      drug_severe_flag_count: 0,
      inferred_null_range_fields: 0,
    },
    extraction_quality: {
      ocr_chunk_count: 8,
      ocr_total_chars: 6400,
      ocr_chars_per_page: 1600,
      ocr_missing_prov_ratio: 0.0,
      inferred_null_range_fields: 0,
    },
    retrieval_features: {
      policy_top_dense_score: 0.89,
      policy_top_sparse_score: 0.82,
      policy_top1_rrf_margin: 0.14,
    },
    policy_chunks: {
      "POL-P2-0001":
        "Inpatient hospitalization for acute pneumonia (ICD-10 J18.9) is covered up to the remaining sum insured after the 30-day initial waiting period.",
      "POL-P4-0003":
        "Standard private room rent is reimbursed up to the policy room rent cap of 5000 per day without proportionate deduction.",
    },
    proposed_quotes: [
      {
        chunk_id: "POL-P2-0001",
        page_no: 2,
        quote:
          "covered up to the remaining sum insured after the 30-day initial waiting period",
      },
      {
        chunk_id: "POL-P4-0003",
        page_no: 4,
        quote:
          "reimbursed up to the policy room rent cap of 5000 per day",
      },
    ],
  };
}

export function buildHallucinatedQuoteDrillInput(): AdjudicateRequestPayload {
  const suffix = String(Math.floor(1000 + Math.random() * 9000));
  return {
    claim: {
      claim_id: `CLM-DRILL-${suffix}`,
      patient_id: "PAT-8812",
      provider_id: "PRV-HIGHRISK-09",
      payer_id: "PAYER_B",
      claim_type: "inpatient",
      hospital_tier: "tier_3",
      icd10_code: "I21.9",
      cpt_code: "92928",
      medications: ["warfarin", "aspirin"],
      requested_amount: 480000,
      sum_insured_remaining: 500000,
      room_rent_claimed: 9500,
      room_rent_cap: 5000,
      days_since_inception: 22,
      policy_waiting_period_days: 30,
      prior_preauth_count_episode: 3,
      drug_severe_flag_count: 1,
      inferred_null_range_fields: 2,
    },
    extraction_quality: {
      ocr_chunk_count: 4,
      ocr_total_chars: 1850,
      ocr_chars_per_page: 616.7,
      ocr_missing_prov_ratio: 0.25,
      inferred_null_range_fields: 2,
    },
    retrieval_features: {
      policy_top_dense_score: 0.54,
      policy_top_sparse_score: 0.41,
      policy_top1_rrf_margin: 0.03,
    },
    policy_chunks: {
      "POL-P2-0001":
        "Claims submitted within the first 30 days of policy inception are subject to waiting period review unless resulting from an acute accident.",
    },
    proposed_quotes: [
      {
        chunk_id: "POL-P2-0001",
        page_no: 2,
        quote: "subject to waiting period review",
      },
      {
        chunk_id: "POL-P2-0001",
        page_no: 2,
        quote:
          "All cardiac procedures are unconditionally waived from the 30-day waiting period.",
      },
    ],
  };
}
