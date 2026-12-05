import React from "react";

const tones = {
  VERIFIED: { color: "#16a34a", bg: "rgba(22,163,74,.12)", label: "Issuer record matched" },
  PARTIALLY_VERIFIED: { color: "#d97706", bg: "rgba(217,119,6,.12)", label: "Partially verified" },
  MISMATCH: { color: "#dc2626", bg: "rgba(220,38,38,.12)", label: "Details do not match" },
  INVALID_OR_REVOKED: { color: "#dc2626", bg: "rgba(220,38,38,.12)", label: "Invalid or revoked record" },
  UNVERIFIED: { color: "#d97706", bg: "rgba(217,119,6,.12)", label: "Not verified by issuer" },
  NOT_ASSESSED: { color: "#64748b", bg: "rgba(100,116,139,.12)", label: "Not assessed" },
};

function Field({ label, value }) {
  if (value === null || value === undefined || value === "") return null;
  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(120px, 0.7fr) minmax(0, 1.3fr)", gap: 12, padding: "8px 0", borderBottom: "1px solid var(--border-subtle, #263247)" }}>
      <span style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 13 }}>{label}</span>
      <span style={{ color: "var(--text-primary, #f1f5f9)", fontSize: 13, overflowWrap: "anywhere" }}>{String(value)}</span>
    </div>
  );
}

export default function CertificateVerificationCard({ report }) {
  if (!report || !report.is_certificate_like) return null;
  const issuer = report.issuer_verification || {};
  const tampering = report.tampering_review || {};
  const status = String(issuer.status || report.status || "UNVERIFIED").toUpperCase();
  const tone = tones[status] || tones.UNVERIFIED;
  const fields = report.extracted_fields || {};
  const signals = Array.isArray(tampering.signals) ? tampering.signals : [];

  return (
    <section className="rp-card rp-in" style={{ borderColor: "var(--border-subtle, #334155)", animationDelay: "140ms" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12, marginBottom: 14 }}>
        <div>
          <div style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 11, fontWeight: 700, letterSpacing: ".09em", textTransform: "uppercase" }}>Certificate verification</div>
          <h2 style={{ margin: "4px 0 0", color: "var(--text-primary, #f1f5f9)", fontSize: 18 }}>Issuer record check</h2>
        </div>
        <span style={{ color: tone.color, background: tone.bg, border: `1px solid ${tone.color}55`, borderRadius: 999, padding: "6px 11px", fontSize: 12, fontWeight: 800 }}>{tone.label}</span>
      </div>

      <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 13, lineHeight: 1.65, margin: "0 0 14px" }}>
        {issuer.reason || "The document could not be compared with a trusted issuer record."}
      </p>
      {issuer.issuer_name && <Field label="Issuer" value={issuer.issuer_name} />}
      {issuer.file_integrity?.status && (
        <div style={{ marginTop: 10, padding: 10, borderRadius: 8, background: issuer.file_integrity.status === "EXACT_MATCH" ? "rgba(22,163,74,.08)" : issuer.file_integrity.status === "DIFFERENT_FROM_ISSUER_COPY" ? "rgba(217,119,6,.10)" : "rgba(100,116,139,.08)", fontSize: 12, color: "var(--text-primary, #f1f5f9)" }}>
          <strong>Original-file hash: {issuer.file_integrity.status.replaceAll("_", " ")}</strong>
          <div style={{ color: "var(--text-secondary, #aab5c5)", marginTop: 3 }}>{issuer.file_integrity.reason}</div>
        </div>
      )}
      {Array.isArray(issuer.not_covered_fields) && issuer.not_covered_fields.length > 0 && (
        <div style={{ marginTop: 10, padding: 10, borderRadius: 8, background: "rgba(217,119,6,.10)", color: "var(--text-primary, #f1f5f9)", fontSize: 13 }}>
          <strong>Not covered by the issuer record:</strong> {issuer.not_covered_fields.join(", ")}. These details could not be verified.
        </div>
      )}
      {Array.isArray(issuer.mismatched_fields) && issuer.mismatched_fields.length > 0 && (
        <div style={{ marginTop: 10, padding: 10, borderRadius: 8, background: "rgba(220,38,38,.08)", color: "var(--text-primary, #f1f5f9)", fontSize: 13 }}>
          <strong>Fields that differ from the issuer record:</strong> {issuer.mismatched_fields.join(", ")}
        </div>
      )}
      {Array.isArray(issuer.missing_document_fields) && issuer.missing_document_fields.length > 0 && (
        <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 12, margin: "8px 0 0" }}>
          Could not extract these required fields: {issuer.missing_document_fields.join(", ")}. Verification remains unconfirmed.
        </p>
      )}

      <div style={{ marginTop: 16 }}>
        <h3 style={{ fontSize: 14, margin: "0 0 6px", color: "var(--text-primary, #f1f5f9)" }}>Extracted certificate details</h3>
        <Field label="Certificate ID" value={fields.certificate_id} />
        <Field label="Recipient name" value={fields.recipient_name} />
        <Field label="Roll / Student ID" value={fields.student_id} />
        <Field label="Marks / Grade" value={fields.marks_or_grade} />
        <Field label="Credential / course" value={fields.credential_title} />
        <Field label="Issue date" value={fields.issue_date} />
        <Field label="Issuer text" value={fields.issuer_name} />
        {!Object.values(fields).some(Boolean) && <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 13 }}>No certificate fields could be extracted. OCR may be unavailable or the scan may be unclear.</p>}
      </div>

      <div style={{ marginTop: 16, paddingTop: 13, borderTop: "1px solid var(--border-subtle, #263247)" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
          <h3 style={{ fontSize: 14, margin: 0, color: "var(--text-primary, #f1f5f9)" }}>Document tampering review</h3>
          <span style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 12, fontWeight: 700 }}>{tampering.status || "NOT_ASSESSED"}</span>
        </div>
        {signals.length ? (
          <ul style={{ margin: "8px 0 0", paddingLeft: 20, color: "var(--text-secondary, #aab5c5)", fontSize: 13, lineHeight: 1.65 }}>
            {signals.map((signal, index) => <li key={`${signal.code || "signal"}-${index}`}>{signal.detail || signal.code}</li>)}
          </ul>
        ) : (
          <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 13, margin: "8px 0 0" }}>No decisive tampering clue was found. A clean scan does not prove the certificate is genuine.</p>
        )}
      </div>

      {report.qr_domain_review?.status && report.qr_domain_review.status !== "NO_QR_URL" && (
        <div style={{ marginTop: 14, padding: 10, borderRadius: 8, background: "var(--bg-surface, rgba(100,116,139,.08))", fontSize: 12 }}>
          <strong style={{ color: "var(--text-primary, #f1f5f9)" }}>QR domain check: {report.qr_domain_review.status.replaceAll("_", " ")}</strong>
          <p style={{ color: "var(--text-secondary, #aab5c5)", margin: "4px 0 0" }}>{report.qr_domain_review.reason}</p>
        </div>
      )}
      {Array.isArray(report.qr_urls) && report.qr_urls.length > 0 && (
        <div style={{ marginTop: 14 }}>
          <h3 style={{ fontSize: 14, margin: "0 0 5px", color: "var(--text-primary, #f1f5f9)" }}>QR code links found</h3>
          {report.qr_urls.map((url, index) => <div key={`${url}-${index}`} style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 12, overflowWrap: "anywhere", padding: "4px 0" }}>{url}</div>)}
          <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 11, margin: "5px 0 0" }}>Links are displayed only; the system does not open or trust them automatically.</p>
        </div>
      )}

      <p style={{ color: "var(--text-secondary, #aab5c5)", fontSize: 11, lineHeight: 1.6, margin: "16px 0 0" }}>
        This result is based on the configured issuer registry and available file evidence. OCR can misread details. "Unverified" does not mean fake; issuer-record matching does not prove that every visual element is original.
      </p>
    </section>
  );
}
