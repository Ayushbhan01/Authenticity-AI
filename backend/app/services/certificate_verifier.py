"""Certificate/document screening with explicit issuer-record verification.

This module deliberately separates two questions:
1) Does the certificate's extracted data match a configured trusted issuer record?
2) Are there document-level clues that deserve manual tampering review?

It never declares a document genuine from metadata, OCR, fonts, QR text, or ELA alone.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import zipfile
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 35 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_OCR_PAGES = 30
MAX_OCR_PIXELS = 24_000_000

CERTIFICATE_TERMS = (
    "certificate", "certification", "certified", "diploma", "transcript",
    "degree", "award", "achievement", "completion", "credential",
    "this is to certify", "successfully completed", "has been awarded",
)

FIELD_PATTERNS = {
    "certificate_id": [
        r"(?:certificate|credential|registration|serial|reference|record)\s*(?:id|no\.?|number|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9_./\-]{3,})",
        r"\bID\s*[:#]\s*([A-Z0-9][A-Z0-9_./\-]{3,})",
    ],
    "recipient_name": [
        r"(?:this is to certify that|certify that|presented to|awarded to|conferred upon|recipient name|student name|candidate name|name of the recipient)\s*[:\-]?\s*([A-Z][A-Za-z .,'\-]{2,80})",
        r"(?:mr\.?|mrs\.?|ms\.?|miss)\s+([A-Z][A-Za-z .,'\-]{2,70})",
    ],
    "student_id": [
        r"\b(?:roll\s*(?:no\.?|number)|enrollment\s*(?:no\.?|number)|enrolment\s*(?:no\.?|number)|student\s*id|candidate\s*id)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9_./\-]{1,})",
    ],
    "marks_or_grade": [
        r"\b(?:marks?(?:\s+obtained)?|score|percentage|grade|cgpa|gpa|sgpa|aggregate)\s*[:\-]?\s*([A-Z0-9][A-Z0-9+./% -]{0,39})",
    ],
    "credential_title": [
        r"(?:course|program(?:me)?|degree|credential|certificate|award)\s*(?:title|name)?\s*[:\-]\s*([^\n]{3,120})",
        r"successfully completed\s+(?:the\s+)?([^\n]{3,120})",
    ],
    "issuer_name": [
        r"(?:issuer|issued by|awarded by|offered by|institution|university|college|institute|organization|organisation)\s*[:\-]?\s*([^\n]{3,120})",
    ],
    "issue_date": [
        r"(?:issue date|date of issue|issued on|date awarded|completion date|date of completion)\s*[:\-]?\s*([^\n]{4,50})",
    ],
}

_DATE_FORMATS = (
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y",
    "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y",
)


def _normalise(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _normalise_name(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _normalise_mark(value: Any) -> str:
    # Preserve decimal points, fraction separators, percent signs and grade '+'.
    return re.sub(r"[^A-Z0-9+%./-]", "", str(value or "").upper())


def _normalise_date(value: Any) -> Optional[str]:
    raw = str(value or "").strip()
    if not raw:
        return None
    raw = re.sub(r"\b(?:st|nd|rd|th)\b", "", raw, flags=re.I).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            pass
    match = re.search(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", raw)
    if match:
        a, b, year = map(int, match.groups())
        # Ambiguous numeric dates are interpreted as day/month/year by default.
        try:
            return date(year, b, a).isoformat()
        except ValueError:
            try:
                return date(year, a, b).isoformat()
            except ValueError:
                return None
    return None


def _clean_field(value: str) -> str:
    value = re.split(r"\|", value.strip())[0]
    value = re.sub(r"\s+", " ", value)
    value = value.strip(" \t:;,-–—")
    # Remove common OCR label/sentence bleed-through after a recipient or title.
    value = re.sub(r"\b(?:date|signature|authorized signatory|certificate id)\b.*$", "", value, flags=re.I).strip()
    value = re.sub(r"\b(?:has|have|who|for successful completion|in recognition of)\b.*$", "", value, flags=re.I).strip()
    return value[:120]


def _extract_fields(text: str) -> Dict[str, Optional[str]]:
    fields: Dict[str, Optional[str]] = {k: None for k in FIELD_PATTERNS}
    if not text:
        return fields
    # Normalize line endings but retain line boundaries for label/value extraction.
    cleaned = text.replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    for field, patterns in FIELD_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.I | re.M)
            if match:
                candidate = _clean_field(match.group(1))
                if field in {"certificate_id", "student_id"}:
                    candidate = re.sub(r"[^A-Za-z0-9_./-]", "", candidate)
                elif field == "issue_date":
                    date_value = _normalise_date(candidate)
                    candidate = date_value or candidate
                elif field == "marks_or_grade":
                    candidate = re.sub(r"\s+", "", candidate).upper()
                minimum_length = 1 if field == "marks_or_grade" else (2 if field == "student_id" else (4 if field == "certificate_id" else 3))
                if len(candidate) >= minimum_length:
                    fields[field] = candidate
                    break
    # A certificate layout commonly places the recipient name on the next line.
    lines = [re.sub(r"\s+", " ", x).strip(" :-") for x in cleaned.splitlines() if x.strip()]
    if not fields["recipient_name"]:
        for i, line in enumerate(lines[:-1]):
            if re.search(r"presented to|awarded to|certify that|conferred upon|recipient name|student name", line, re.I):
                candidate = _clean_field(lines[i + 1])
                if 3 <= len(candidate) <= 80 and not re.search(r"certificate|date|course|signature|number", candidate, re.I):
                    fields["recipient_name"] = candidate
                    break

    # Many genuine certificates print the course/degree as an unlabelled line
    # immediately after the recipient name. Only use a contextual fallback;
    # never guess a title from an arbitrary heading elsewhere in the document.
    if not fields["credential_title"] and fields.get("recipient_name"):
        wanted_name = _normalise_name(fields["recipient_name"])
        recipient_index = next(
            (i for i, line in enumerate(lines) if _normalise_name(line) == wanted_name),
            None,
        )
        if recipient_index is not None:
            excluded = re.compile(
                r"certificate|certification|diploma|transcript|degree|award|achievement|completion|"
                r"successfully completed|issued? by|awarded by|date|signature|signatory|"
                r"certificate id|serial|registration|reference|this is to certify|authorized|authorised",
                re.I,
            )
            for candidate_line in lines[recipient_index + 1 : recipient_index + 5]:
                candidate = _clean_field(candidate_line)
                words = candidate.split()
                if (
                    5 <= len(candidate) <= 120
                    and len(words) >= 2
                    and not excluded.search(candidate)
                    and not re.search(r"^[-|\d\W_]+$", candidate)
                    and not re.search(r"\b(?:19|20)\d{2}\b", candidate)
                ):
                    fields["credential_title"] = candidate
                    break
    return fields


def _extract_text(path: Path) -> Tuple[str, Dict[str, Any], List[str]]:
    """Extract selectable text first, then OCR scanned/image documents if needed."""
    ext = path.suffix.lower()
    text_parts: List[str] = []
    technical: Dict[str, Any] = {"format": ext.lstrip("."), "ocr_used": False, "ocr_pages": 0}
    notices: List[str] = []

    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(path)
            technical["page_count"] = len(doc)
            technical["pdf_metadata"] = {str(k): str(v)[:300] for k, v in (doc.metadata or {}).items() if v}
            style_counter: Counter[str] = Counter()
            span_count = 0
            annotations = 0
            for page_index, page in enumerate(doc[:MAX_PDF_PAGES]):
                page_text = page.get_text("text") or ""
                if page_text.strip():
                    text_parts.append(page_text)
                try:
                    annotations += sum(1 for _ in (page.annots() or []))
                except Exception:
                    pass
                try:
                    page_dict = page.get_text("dict")
                    for block in page_dict.get("blocks", []):
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                label = f"{str(span.get('font','?'))[:60]}|{round(float(span.get('size',0)),1)}|{span.get('color','?')}"
                                if str(span.get("text", "")).strip():
                                    style_counter[label] += len(str(span.get("text", "")))
                                    span_count += 1
                except Exception:
                    pass
            technical["pages_scanned"] = min(len(doc), MAX_PDF_PAGES)
            technical["annotation_count"] = annotations
            technical["eof_marker_count"] = path.read_bytes().count(b"%%EOF")
            technical["text_style_variant_count"] = len(style_counter)
            technical["text_span_count"] = span_count
            technical["dominant_text_styles"] = [k for k, _ in style_counter.most_common(5)]

            # OCR only pages where selectable text is absent or nearly absent.
            text_word_count = sum(len(p.split()) for p in text_parts)
            if text_word_count < 20:
                try:
                    import pytesseract
                    from PIL import Image
                    configured_tesseract = os.getenv("TESSERACT_CMD", "").strip()
                    if configured_tesseract:
                        pytesseract.pytesseract.tesseract_cmd = configured_tesseract
                    ocr_pages = 0
                    for page_index, page in enumerate(doc[:min(len(doc), MAX_OCR_PAGES)]):
                        if (page.get_text("text") or "").strip():
                            continue
                        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                        if pix.width * pix.height > MAX_OCR_PIXELS:
                            continue
                        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        ocr_text = pytesseract.image_to_string(image, lang=os.getenv("CERT_OCR_LANG", "eng"))
                        if ocr_text.strip():
                            text_parts.append(ocr_text)
                            ocr_pages += 1
                    technical["ocr_used"] = ocr_pages > 0
                    technical["ocr_pages"] = ocr_pages
                except Exception as exc:
                    notices.append(f"OCR unavailable: {type(exc).__name__}: {exc}")
            doc.close()
        except Exception as exc:
            notices.append(f"PDF text extraction unavailable: {type(exc).__name__}: {exc}")

    elif ext == ".docx":
        try:
            from xml.etree import ElementTree as ET
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml")
                root = ET.fromstring(xml)
                ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                paras = []
                for paragraph in root.findall(".//w:p", ns):
                    value = "".join((node.text or "") for node in paragraph.findall(".//w:t", ns))
                    if value.strip():
                        paras.append(value)
                text_parts.append("\n".join(paras))
                inserted = len(root.findall(".//w:ins", ns))
                deleted = len(root.findall(".//w:del", ns))
                technical["tracked_insertions"] = inserted
                technical["tracked_deletions"] = deleted
                technical["docx_comments_present"] = "word/comments.xml" in archive.namelist()
                try:
                    core = ET.fromstring(archive.read("docProps/core.xml"))
                    core_ns = {"dc": "http://purl.org/dc/elements/1.1/", "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties", "dcterms": "http://purl.org/dc/terms/"}
                    for tag in ("creator", "lastModifiedBy", "revision", "created", "modified"):
                        elem = core.find(f".//{{*}}{tag}")
                        if elem is not None and elem.text:
                            technical[f"docx_{tag}"] = elem.text[:200]
                except Exception:
                    pass
        except Exception as exc:
            notices.append(f"DOCX text extraction unavailable: {type(exc).__name__}: {exc}")

    elif ext in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}:
        try:
            from PIL import Image
            import pytesseract
            configured_tesseract = os.getenv("TESSERACT_CMD", "").strip()
            if configured_tesseract:
                pytesseract.pytesseract.tesseract_cmd = configured_tesseract
            with Image.open(path) as image:
                image = image.convert("RGB")
                if image.width * image.height > MAX_OCR_PIXELS:
                    image.thumbnail((5000, 5000))
                text_parts.append(pytesseract.image_to_string(image, lang=os.getenv("CERT_OCR_LANG", "eng")))
                technical["ocr_used"] = True
                technical["ocr_pages"] = 1
                technical["image_dimensions"] = f"{image.width}x{image.height}"
        except Exception as exc:
            notices.append(f"Image OCR unavailable: {type(exc).__name__}: {exc}")

    elif ext == ".txt":
        try:
            text_parts.append(path.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception as exc:
            notices.append(f"Text extraction unavailable: {type(exc).__name__}: {exc}")

    return "\n\n".join(x for x in text_parts if x).strip()[:500_000], technical, notices


def _decode_qr(path: Path) -> List[str]:
    """Decode QR text locally only; never fetch or trust the decoded URL automatically."""
    try:
        import cv2
        import fitz
        import numpy as np
        from PIL import Image
        candidates = []
        if path.suffix.lower() == ".pdf":
            doc = fitz.open(path)
            for page in doc[:min(len(doc), 8)]:
                pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                else:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                candidates.append(arr)
            doc.close()
        elif path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
            image = cv2.imread(str(path))
            if image is not None:
                candidates.append(image)
        detector = cv2.QRCodeDetector()
        found: List[str] = []
        for image in candidates:
            value, _, _ = detector.detectAndDecode(image)
            if value and value not in found:
                found.append(value[:1000])
        return found[:10]
    except Exception:
        return []


def _load_registry() -> Tuple[Dict[str, Any], Optional[str]]:
    configured = os.getenv("CERTIFICATE_ISSUER_REGISTRY", "").strip()
    if configured:
        path = Path(configured).expanduser()
    else:
        path = Path(__file__).resolve().parents[2] / "data" / "trusted_issuer_records.json"
    if not path.exists():
        return {"issuers": []}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("issuers", []), list):
            raise ValueError("Registry must be a JSON object containing an issuers array.")
        return data, str(path)
    except Exception as exc:
        return {"issuers": []}, f"Registry error: {type(exc).__name__}: {exc}"


def _verify_issuer_record(
    fields: Dict[str, Optional[str]],
    registry: Dict[str, Any],
    registry_path: Optional[str],
    current_file_sha256: str,
) -> Dict[str, Any]:
    cert_id = fields.get("certificate_id")
    if not cert_id:
        return {"status": "UNVERIFIED", "verified": False, "source": "trusted issuer records", "reason": "Certificate ID could not be reliably extracted; no record lookup was performed.", "file_integrity": {"status": "NOT_CONFIGURED", "reason": "No matching issuer record or original-file hash is available."}}

    candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for issuer in registry.get("issuers", []):
        if not isinstance(issuer, dict):
            continue
        records = issuer.get("records", [])
        if not isinstance(records, list):
            continue
        for record in records:
            if isinstance(record, dict) and _normalise(record.get("certificate_id")) == _normalise(cert_id):
                candidates.append((issuer, record))

    if not candidates:
        reason = "No matching certificate ID exists in the configured trusted issuer registry. This is not proof that the certificate is fake."
        if not registry.get("issuers"):
            reason = "No trusted issuer records are configured. Genuine/fake status cannot be established from the uploaded file alone."
        return {"status": "UNVERIFIED", "verified": False, "source": "trusted issuer records", "reason": reason, "file_integrity": {"status": "NOT_CONFIGURED", "reason": "No matching issuer record or original-file hash is available."}}

    if len(candidates) != 1:
        return {"status": "UNVERIFIED", "verified": False, "source": "trusted issuer records", "reason": "The certificate ID matched more than one issuer record; the lookup is ambiguous.", "matching_records": len(candidates), "file_integrity": {"status": "NOT_CONFIGURED", "reason": "The issuer record lookup is ambiguous."}}

    issuer, record = candidates[0]
    expected_hash = str(record.get("file_sha256") or "").strip().lower().removeprefix("sha256:")
    if expected_hash:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            file_integrity = {"status": "INVALID_CONFIG", "reason": "The issuer record contains an invalid SHA-256 value."}
        elif expected_hash == current_file_sha256.lower():
            file_integrity = {"status": "EXACT_MATCH", "reason": "The uploaded file SHA-256 exactly matches the hash supplied in the issuer record."}
        else:
            file_integrity = {"status": "DIFFERENT_FROM_ISSUER_COPY", "reason": "The uploaded file is not byte-for-byte identical to the issuer-supplied original. A resave, scan or metadata change can also alter the hash; inspect the other evidence."}
    else:
        file_integrity = {"status": "NOT_CONFIGURED", "reason": "No official original-file SHA-256 was supplied by the issuer."}
    required = ("recipient_name", "credential_title", "issue_date")
    optional_comparable = ("student_id", "marks_or_grade")
    required += tuple(k for k in optional_comparable if str(record.get(k) or "").strip())
    missing_record_fields = [k for k in required if not str(record.get(k) or "").strip()]
    missing_document_fields = [k for k in required if not str(fields.get(k) or "").strip()]
    unparseable_dates = []
    if str(record.get("issue_date") or "").strip() and not _normalise_date(record.get("issue_date")):
        unparseable_dates.append("registry.issue_date")
    if str(fields.get("issue_date") or "").strip() and not _normalise_date(fields.get("issue_date")):
        unparseable_dates.append("document.issue_date")
    record_status = str(record.get("status") or "").strip().lower()
    if missing_record_fields or missing_document_fields or unparseable_dates or not record_status:
        return {
            "status": "UNVERIFIED", "verified": False, "source": "trusted issuer records",
            "issuer_name": issuer.get("issuer_name"), "reason": "The record was found, but a required field is missing, the issue date could not be parsed, or the issuer record has no explicit status.",
            "missing_registry_fields": missing_record_fields, "missing_document_fields": missing_document_fields,
            "unparseable_dates": unparseable_dates,
            "registry_status_missing": not bool(record_status),
            "file_integrity": file_integrity,
        }

    comparisons = {
        "certificate_id": _normalise(cert_id) == _normalise(record.get("certificate_id")),
        "recipient_name": _normalise_name(fields.get("recipient_name")) == _normalise_name(record.get("recipient_name")),
        "credential_title": _normalise(fields.get("credential_title")) == _normalise(record.get("credential_title")),
        "issue_date": (_normalise_date(fields.get("issue_date")) == _normalise_date(record.get("issue_date"))),
    }
    if str(record.get("student_id") or "").strip():
        comparisons["student_id"] = _normalise(fields.get("student_id")) == _normalise(record.get("student_id"))
    if str(record.get("marks_or_grade") or "").strip():
        comparisons["marks_or_grade"] = _normalise_mark(fields.get("marks_or_grade")) == _normalise_mark(record.get("marks_or_grade"))
    # Compare the visible issuer line too when OCR could extract one.
    if fields.get("issuer_name") and issuer.get("issuer_name"):
        comparisons["issuer_name"] = (
            _normalise_name(fields.get("issuer_name")) == _normalise_name(issuer.get("issuer_name"))
        )
    mismatches = [key for key, same in comparisons.items() if not same]
    if record_status not in {"valid", "active", "issued"}:
        return {
            "status": "INVALID_OR_REVOKED", "verified": False, "source": "trusted issuer records",
            "issuer_name": issuer.get("issuer_name"), "comparisons": comparisons,
            "reason": f"The issuer registry record status is '{record_status}'. Contact the issuer for confirmation.",
            "file_integrity": file_integrity,
        }
    if mismatches:
        return {
            "status": "MISMATCH", "verified": False, "source": "trusted issuer records",
            "issuer_name": issuer.get("issuer_name"), "comparisons": comparisons,
            "mismatched_fields": mismatches,
            "reason": "The certificate ID exists in the trusted registry, but one or more extracted details do not match the issuer record.",
            "file_integrity": file_integrity,
        }
    not_covered_fields = [
        key for key in optional_comparable
        if str(fields.get(key) or "").strip() and not str(record.get(key) or "").strip()
    ]
    verified_fields = [key for key, same in comparisons.items() if same]
    if not_covered_fields:
        return {
            "status": "PARTIALLY_VERIFIED", "verified": False, "source": "trusted issuer records",
            "issuer_name": issuer.get("issuer_name"), "comparisons": comparisons,
            "verified_fields": verified_fields, "not_covered_fields": not_covered_fields,
            "reason": "The core certificate details match the issuer record, but one or more extracted details (such as roll number or marks/grade) are not present in the registry and therefore could not be verified.",
            "file_integrity": file_integrity,
        }
    return {
        "status": "VERIFIED", "verified": True, "source": "trusted issuer records",
        "issuer_name": issuer.get("issuer_name"), "comparisons": comparisons,
        "verified_fields": verified_fields,
        "reason": "Certificate ID and all fields covered by the configured active issuer record match. This verifies only those recorded details, not every visual element of the file.",
        "file_integrity": file_integrity,
    }


def _review_qr_domains(qr_urls: List[str], registry: Dict[str, Any], issuer_result: Dict[str, Any]) -> Dict[str, Any]:
    if not qr_urls:
        return {"status": "NO_QR_URL", "reason": "No URL was decoded from the document QR code."}
    matched_issuer_name = issuer_result.get("issuer_name")
    if not matched_issuer_name:
        return {"status": "NOT_CHECKED", "reason": "No unique issuer record was matched, so issuer-domain comparison was not possible."}
    issuers = [
        item for item in registry.get("issuers", [])
        if isinstance(item, dict) and _normalise_name(item.get("issuer_name")) == _normalise_name(matched_issuer_name)
    ]
    domains = []
    for item in issuers:
        configured_domains = item.get("trusted_domains", [])
        if isinstance(configured_domains, list):
            domains.extend(str(x).lower().strip().lstrip(".") for x in configured_domains if str(x).strip())
    if not domains:
        return {"status": "NOT_CONFIGURED", "reason": "The matched issuer has no trusted_domains allowlist configured."}

    results = []
    for url in qr_urls:
        host = (urlparse(url).hostname or "").lower().rstrip(".")
        match = any(host == domain or host.endswith("." + domain) for domain in domains)
        results.append({"url": url, "host": host, "matches_configured_domain": match})
    status = "MATCHES_CONFIGURED_DOMAIN" if all(x["matches_configured_domain"] for x in results) else "DOMAIN_NOT_IN_CONFIGURED_ALLOWLIST"
    return {
        "status": status,
        "results": results,
        "configured_domains": sorted(set(domains)),
        "reason": "The QR URL host was compared with domains configured by the issuer administrator. This is a domain allowlist check only; the URL was not opened and the page/record was not remotely validated.",
    }


def _tampering_review(path: Path, technical: Dict[str, Any], text: str) -> Dict[str, Any]:
    signals: List[Dict[str, str]] = []
    ext = path.suffix.lower()
    if ext == ".pdf":
        eof_count = int(technical.get("eof_marker_count", 0) or 0)
        if eof_count > 1:
            signals.append({"code": "PDF_INCREMENTAL_UPDATE_HINT", "level": "LOW", "detail": f"PDF contains {eof_count} EOF markers; this can occur after incremental saves and does not prove tampering."})
        style_count = int(technical.get("text_style_variant_count", 0) or 0)
        if style_count > 1:
            signals.append({"code": "PDF_MULTIPLE_TEXT_STYLES", "level": "INFO", "detail": f"PDF text uses {style_count} font/size/color style variants; normal certificate templates also use multiple styles."})
        if int(technical.get("annotation_count", 0) or 0) > 0:
            signals.append({"code": "PDF_ANNOTATIONS_PRESENT", "level": "INFO", "detail": "PDF annotations were found; comments and form elements can be legitimate."})
    if ext == ".docx":
        changes = int(technical.get("tracked_insertions", 0) or 0) + int(technical.get("tracked_deletions", 0) or 0)
        if changes:
            signals.append({"code": "DOCX_TRACKED_CHANGES", "level": "LOW", "detail": f"DOCX contains {technical.get('tracked_insertions', 0)} tracked insertions and {technical.get('tracked_deletions', 0)} tracked deletions."})
        if technical.get("docx_comments_present"):
            signals.append({"code": "DOCX_COMMENTS_PRESENT", "level": "INFO", "detail": "DOCX contains a comments part; comments may be legitimate review notes."})
    # Metadata editor strings are intentionally descriptive only.
    metadata_text = " ".join(str(v) for v in (technical.get("pdf_metadata") or {}).values()).lower()
    if any(term in metadata_text for term in ("photoshop", "canva", "firefly", "acrobat", "libreoffice")):
        signals.append({"code": "EDITOR_METADATA_PRESENT", "level": "INFO", "detail": "The file metadata mentions an editing/export application. This does not establish what was edited or whether the content is false."})

    status = "REVIEW_RECOMMENDED" if any(s["level"] == "LOW" for s in signals) else "NO_DECISIVE_TAMPERING_EVIDENCE"
    if not text.strip():
        status = "NOT_ASSESSED"
    return {
        "status": status,
        "signals": signals,
        "limitations": [
            "PDF revision markers, metadata, multiple fonts and annotations are clues only; they are not proof of tampering.",
            "A flattened or re-created certificate may contain no recoverable edit history.",
            "A clean forensic scan cannot prove that the issuer actually awarded the credential.",
        ],
    }


class CertificateVerifier:
    """Public service used by the existing FastAPI analyze route."""

    @staticmethod
    def analyze(file_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        path = Path(file_path)
        evidence: List[Dict[str, Any]] = []
        base = {
            "is_certificate_like": False,
            "status": "NOT_A_CERTIFICATE",
            "extracted_fields": {},
            "issuer_verification": {"status": "UNVERIFIED", "verified": False, "reason": "Not assessed."},
            "tampering_review": {"status": "NOT_ASSESSED", "signals": [], "limitations": []},
        }
        if not path.is_file():
            base["status"] = "ANALYSIS_ERROR"
            base["error"] = "File not found."
            return base, []
        if path.stat().st_size > MAX_FILE_BYTES:
            base["status"] = "ANALYSIS_LIMIT"
            base["error"] = f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB certificate-inspection limit."
            return base, []

        text, technical, notices = _extract_text(path)
        fields = _extract_fields(text)
        qr_values = _decode_qr(path)
        filename_hint = any(term in path.stem.lower() for term in ("certificate", "certification", "diploma", "transcript", "credential"))
        looks_like_certificate = any(term in text.lower() for term in CERTIFICATE_TERMS) or bool(fields.get("certificate_id")) or filename_hint
        if not looks_like_certificate:
            base.update({"extraction_status": "OCR_UNAVAILABLE" if notices else "NO_CERTIFICATE_TERMS", "technical_checks": technical, "notices": notices})
            return base, []

        registry, registry_path = _load_registry()
        if registry_path and registry_path.startswith("Registry error:"):
            notices.append(registry_path)
            registry_path = None
        current_file_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        issuer_result = _verify_issuer_record(fields, registry, registry_path, current_file_sha256)
        tampering = _tampering_review(path, technical, text)
        qr_urls = []
        for item in qr_values:
            parsed = urlparse(item)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                qr_urls.append(item)
        qr_domain_review = _review_qr_domains(qr_urls, registry, issuer_result)

        report = {
            "is_certificate_like": True,
            "status": issuer_result.get("status", "UNVERIFIED"),
            "extracted_fields": fields,
            "issuer_verification": issuer_result,
            "tampering_review": tampering,
            "technical_checks": technical,
            "qr_values": qr_values,
            "qr_urls": qr_urls,
            "qr_domain_review": qr_domain_review,
            "extraction_status": "TEXT_EXTRACTED" if text else "NO_TEXT_EXTRACTED",
            "extracted_word_count": len(text.split()),
            "extracted_text_preview": text[:1200],
            "notices": notices,
            "file_sha256": current_file_sha256,
        }

        if issuer_result.get("status") == "VERIFIED":
            evidence.append({
                "id": "CERT_ISSUER_RECORD_MATCH", "title": "Certificate details matched a trusted issuer record",
                "category": "Certificate Verification", "severity": "Informational",
                "description": "The extracted certificate ID and required details matched one unique active record in the configured trusted registry. This does not validate every visual element or guarantee that the uploaded file is the original issued file.",
                "technical_details": json.dumps(issuer_result, ensure_ascii=False)[:2000],
            })
        elif issuer_result.get("status") == "MISMATCH":
            evidence.append({
                "id": "CERT_ISSUER_RECORD_MISMATCH", "title": "Certificate details differ from the issuer record",
                "category": "Certificate Verification", "severity": "High",
                "description": "A certificate ID was found in the trusted issuer registry, but one or more extracted fields did not match. Review the original issuer record before taking action.",
                "technical_details": json.dumps(issuer_result, ensure_ascii=False)[:2000],
            })
        elif issuer_result.get("status") == "PARTIALLY_VERIFIED":
            evidence.append({
                "id": "CERT_ISSUER_PARTIAL_MATCH", "title": "Only part of the certificate details could be verified",
                "category": "Certificate Verification", "severity": "Informational",
                "description": "Core fields matched, but some extracted fields were not covered by the issuer record. Those fields remain unverified.",
                "technical_details": json.dumps(issuer_result, ensure_ascii=False)[:2000],
            })
        elif issuer_result.get("status") == "INVALID_OR_REVOKED":
            evidence.append({
                "id": "CERT_ISSUER_INVALID_OR_REVOKED", "title": "Issuer record is not active",
                "category": "Certificate Verification", "severity": "High",
                "description": "The matching issuer record is marked invalid, expired, or revoked. Confirm the current status with the issuing institution.",
                "technical_details": json.dumps(issuer_result, ensure_ascii=False)[:2000],
            })
        else:
            evidence.append({
                "id": "CERT_ISSUER_UNVERIFIED", "title": "Certificate could not be verified against issuer records",
                "category": "Certificate Verification", "severity": "Informational",
                "description": "No authoritative issuer-record match was established. Unverified does not mean fake or tampered.",
                "technical_details": json.dumps(issuer_result, ensure_ascii=False)[:2000],
            })

        if qr_domain_review.get("status") == "DOMAIN_NOT_IN_CONFIGURED_ALLOWLIST":
            evidence.append({
                "id": "CERT_QR_DOMAIN_NOT_ALLOWLISTED", "title": "QR URL domain is not on the issuer allowlist",
                "category": "Certificate Verification", "severity": "Low",
                "description": "The decoded QR URL uses a domain not listed in the configured issuer allowlist. This is a review clue, not proof of fraud; some issuers use third-party verification providers.",
                "technical_details": json.dumps(qr_domain_review, ensure_ascii=False)[:2000],
            })
        elif qr_domain_review.get("status") == "MATCHES_CONFIGURED_DOMAIN":
            evidence.append({
                "id": "CERT_QR_DOMAIN_ALLOWLISTED", "title": "QR URL matches a configured issuer domain",
                "category": "Certificate Verification", "severity": "Informational",
                "description": "The QR URL host matches a domain configured by the issuer administrator. The target page and certificate record were not remotely validated.",
                "technical_details": json.dumps(qr_domain_review, ensure_ascii=False)[:2000],
            })

        file_integrity = issuer_result.get("file_integrity", {})
        if file_integrity.get("status") == "DIFFERENT_FROM_ISSUER_COPY":
            evidence.append({
                "id": "CERT_ORIGINAL_FILE_HASH_DIFFERENT", "title": "Uploaded file differs from issuer-supplied original hash",
                "category": "Certificate Verification", "severity": "Medium",
                "description": "The uploaded file is not byte-for-byte identical to the hash stored by the issuer. Resaving, scanning or metadata changes can also change a file hash; review before concluding that the certificate content was altered.",
                "technical_details": file_integrity.get("reason", ""),
            })
        elif file_integrity.get("status") == "EXACT_MATCH":
            evidence.append({
                "id": "CERT_ORIGINAL_FILE_HASH_MATCH", "title": "Uploaded file hash matches issuer-supplied original",
                "category": "Certificate Verification", "severity": "Informational",
                "description": "The complete uploaded file is byte-for-byte identical to the SHA-256 hash supplied by the issuer. This is strong file-integrity evidence for that exact copy.",
                "technical_details": file_integrity.get("reason", ""),
            })

        for signal in tampering.get("signals", []):
            evidence.append({
                "id": f"CERT_{signal['code']}", "title": signal["code"].replace("_", " ").title(),
                "category": "Document Forensics", "severity": "Low" if signal["level"] == "LOW" else "Informational",
                "description": signal["detail"], "technical_details": signal["code"],
            })
        if notices:
            evidence.append({
                "id": "CERT_EXTRACTION_LIMITATIONS", "title": "Some certificate checks were unavailable",
                "category": "System", "severity": "Informational",
                "description": "Some text, OCR or QR extraction steps could not run. Missing extraction is not evidence of forgery.",
                "technical_details": " | ".join(notices)[:2000],
            })
        return report, evidence
