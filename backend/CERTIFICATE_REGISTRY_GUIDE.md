# Trusted certificate record registry

The verifier only returns `VERIFIED` when an extracted certificate ID maps to exactly one record and the required fields match. An empty registry always returns `UNVERIFIED`.

## Setup

1. Copy `data/trusted_issuer_records.example.json` to `data/trusted_issuer_records.json`.
2. Add records exported or confirmed by the issuing institution (or by an administrator authorised to verify them).
3. Keep `trusted_issuer_records.json` private. Do not commit real student/employee data to GitHub. Add it to `.gitignore`.

## Record format

```json
{
  "version": 1,
  "issuers": [
    {
      "issuer_id": "institution-key",
      "issuer_name": "Official institution name",
      "trusted_domains": ["official-domain.example"],
      "records": [
        {
          "certificate_id": "ID FROM THE OFFICIAL ISSUER RECORD",
          "recipient_name": "Name exactly as recorded by the issuer",
          "credential_title": "Course / degree / credential title",
          "issue_date": "2026-10-31",
          "status": "valid",
          "student_id": "OPTIONAL_ROLL_OR_ENROLLMENT_ID",
          "marks_or_grade": "OPTIONAL_MARKS_PERCENTAGE_OR_GRADE",
          "file_sha256": "OPTIONAL_64_CHARACTER_SHA256_FROM_THE_ISSUER"
        }
      ]
    }
  ]
}
```

`certificate_id`, `recipient_name`, `credential_title`, `issue_date` and an explicit `status` are required for a positive match. `student_id` (roll/enrollment number) and `marks_or_grade` are optional, but when included in the issuer record they are also required to match before a positive verification. If such a field is extracted from the document but is absent from the issuer record, the result is `PARTIALLY_VERIFIED` and that field is explicitly listed as not covered. A revoked, expired or invalid record should use a status other than `valid`, `active` or `issued` (for example `revoked`). `file_sha256` is optional, but when supplied by the issuer it allows exact byte-for-byte comparison with the issued file. A different file hash can also result from a normal re-save or scan, so it is a file-integrity clue rather than automatic proof of content fraud.

## Important

- This is a local trusted-record lookup for a controlled demo or institution-authorised dataset; it is not connected to every university or certificate provider.
- Do not label a QR code URL as trusted just because it exists. QR values are decoded locally and are not opened automatically.
- If an issuer offers a verification API, integrate that issuer's documented API with authentication and rate limits. Do not scrape private student records.
- OCR can misread names and IDs. Confirm extracted fields against the visible document before treating a mismatch as fraud.
- Visual/font/metadata clues are review signals only. Flattened or re-created documents can erase traces. A clean scan does not prove authenticity.
