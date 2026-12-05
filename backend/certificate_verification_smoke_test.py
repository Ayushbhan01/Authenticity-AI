"""Local smoke test for certificate field extraction and trusted-record matching."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path

import fitz

from app.services.certificate_verifier import CertificateVerifier
from app.services.document_analyzer import DocumentAnalyzer

SAMPLE_TEXT = """CERTIFICATE OF COMPLETION
This is to certify that
Anshul Pandey
has successfully completed
Java Programming Fundamentals
Certificate ID: KCC-2026-0001
Issue Date: 31 October 2026
Issued by: Example Institute of Technology
"""


def create_pdf(path: Path, name: str = "Anshul Pandey") -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    text = SAMPLE_TEXT.replace("Anshul Pandey", name)
    page.insert_textbox(fitz.Rect(55, 80, 540, 500), text, fontsize=18, fontname="helv", lineheight=1.5)
    doc.save(path)
    doc.close()


def run() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        pdf = root / "sample_certificate.pdf"
        registry = root / "issuer_records.json"
        create_pdf(pdf)

        # The upgraded document analyzer must still process a searchable PDF.
        document_result, document_evidence = DocumentAnalyzer.analyze(pdf, {})
        assert document_result.get("document_format_check", {}).get("pdf_header_valid") is True, document_result
        assert isinstance(document_evidence, list), document_evidence

        # With no registry, the document must never be declared verified.
        os.environ["CERTIFICATE_ISSUER_REGISTRY"] = str(registry)
        registry.write_text(json.dumps({"version": 1, "issuers": []}), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(pdf)
        assert report["is_certificate_like"] is True, report
        assert report["issuer_verification"]["status"] == "UNVERIFIED", report

        registry.write_text(json.dumps({
            "version": 1,
            "issuers": [{
                "issuer_id": "test-issuer",
                "issuer_name": "Example Institute of Technology",
                "trusted_domains": ["example.edu"],
                "records": [{
                    "certificate_id": "KCC-2026-0001",
                    "recipient_name": "Anshul Pandey",
                    "credential_title": "Java Programming Fundamentals",
                    "issue_date": "2026-10-31",
                    "status": "valid"
                }]
            }]
        }), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(pdf)
        assert report["issuer_verification"]["status"] == "VERIFIED", report["issuer_verification"]

        # Optional issuer-provided SHA-256 can confirm the exact original file copy.
        original_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
        registry_data = json.loads(registry.read_text(encoding="utf-8"))
        registry_data["issuers"][0]["records"][0]["file_sha256"] = original_hash
        registry.write_text(json.dumps(registry_data), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(pdf)
        assert report["issuer_verification"]["file_integrity"]["status"] == "EXACT_MATCH", report["issuer_verification"]

        # Re-save the same visible certificate with changed PDF metadata.
        doc = fitz.open(pdf)
        doc.set_metadata({"producer": "Test resave"})
        changed_copy = root / "resaved_certificate.pdf"
        doc.save(changed_copy, garbage=3)
        doc.close()
        report, _ = CertificateVerifier.analyze(changed_copy)
        assert report["issuer_verification"]["status"] == "VERIFIED", report["issuer_verification"]
        assert report["issuer_verification"]["file_integrity"]["status"] == "DIFFERENT_FROM_ISSUER_COPY", report["issuer_verification"]

        # Change visible recipient name while leaving the certificate ID unchanged.
        create_pdf(pdf, "Rahul Sharma")
        report, _ = CertificateVerifier.analyze(pdf)
        assert report["issuer_verification"]["status"] == "MISMATCH", report["issuer_verification"]

        # Roll/enrollment number and marks/grade can also be compared when the
        # issuer has supplied those exact fields in its trusted record.
        detailed_text = SAMPLE_TEXT.replace(
            "Java Programming Fundamentals\nCertificate ID:",
            "Java Programming Fundamentals\nRoll Number: 24CS1001\nMarks Obtained: 92%\nCertificate ID:",
        )
        detailed_pdf = root / "detailed_certificate.pdf"
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(55, 80, 540, 650), detailed_text, fontsize=18, fontname="helv", lineheight=1.5)
        doc.save(detailed_pdf)
        doc.close()
        registry_data = json.loads(registry.read_text(encoding="utf-8"))
        record = registry_data["issuers"][0]["records"][0]
        record.pop("file_sha256", None)
        record["student_id"] = "24CS1001"
        record["marks_or_grade"] = "92%"
        registry.write_text(json.dumps(registry_data), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(detailed_pdf)
        assert report["issuer_verification"]["status"] == "VERIFIED", report["issuer_verification"]
        assert report["extracted_fields"]["student_id"] == "24CS1001", report["extracted_fields"]
        assert report["extracted_fields"]["marks_or_grade"] == "92%", report["extracted_fields"]

        # If the certificate carries a marks field but the issuer registry does
        # not, the result must be partial, never a full VERIFIED result.
        registry_data["issuers"][0]["records"][0].pop("marks_or_grade")
        registry.write_text(json.dumps(registry_data), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(detailed_pdf)
        assert report["issuer_verification"]["status"] == "PARTIALLY_VERIFIED", report["issuer_verification"]

        # The same certificate ID with changed official marks must be a mismatch.
        registry_data["issuers"][0]["records"][0]["marks_or_grade"] = "95%"
        registry.write_text(json.dumps(registry_data), encoding="utf-8")
        report, _ = CertificateVerifier.analyze(detailed_pdf)
        assert report["issuer_verification"]["status"] == "MISMATCH", report["issuer_verification"]
        assert "marks_or_grade" in report["issuer_verification"]["mismatched_fields"]

        print("PASS: empty registry -> UNVERIFIED; core-field match -> VERIFIED; exact hash -> EXACT_MATCH; re-saved copy -> hash difference; changed name/marks -> MISMATCH; roll/marks matched; uncovered marks -> PARTIALLY_VERIFIED")


if __name__ == "__main__":
    run()
