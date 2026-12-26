import type {
  AdjudicateRequestPayload,
  AdjudicationResponse,
  ChatExplainRequestPayload,
  ChatExplainResponse,
  HealthResponse,
  IntakeExtractResponse,
  LedgerEntry,
  LedgerVerifyResponse,
  ReviewRequestPayload,
  ReviewResponse,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_MEDICLAIM_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body?.detail === "string") return body.detail;
    if (body?.detail) return JSON.stringify(body.detail);
  } catch {
    // ignore json parse failure
  }
  return `HTTP ${res.status} ${res.statusText || "Request failed"}`;
}

async function requestJson<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      cache: "no-store",
    });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Network request failed";
    throw new ApiError(
      0,
      `Cannot reach MediClaim API at ${API_BASE_URL}: ${message}`
    );
  }

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function extractIntakePdf(file: File): Promise<IntakeExtractResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<IntakeExtractResponse>("/intake/extract", {
    method: "POST",
    body: formData,
  });
}

export function adjudicateClaim(
  payload: AdjudicateRequestPayload
): Promise<AdjudicationResponse> {
  return requestJson<AdjudicationResponse>("/adjudicate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function submitClaimReview(
  claimId: string,
  payload: ReviewRequestPayload
): Promise<ReviewResponse> {
  return requestJson<ReviewResponse>(
    `/claims/${encodeURIComponent(claimId)}/review`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function verifyAuditLedger(
  ledger: LedgerEntry[]
): Promise<LedgerVerifyResponse> {
  return requestJson<LedgerVerifyResponse>("/ledger/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ audit_ledger: ledger }),
  });
}

export function askClaimChat(
  payload: ChatExplainRequestPayload
): Promise<ChatExplainResponse> {
  return requestJson<ChatExplainResponse>("/chat/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
