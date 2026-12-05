"""Audit the project's real ConvNeXt image detector on manually labelled images.

Run from the backend directory:
    python audit_image_detector.py --manifest detector_test_manifest.csv

Manifest columns: path,label (label must be real or fake)
Paths may be relative to the backend directory or absolute.
This script does NOT modify model weights, thresholds, or project source files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_digest(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:RGB:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def parse_manifest(path: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"path", "label"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain columns named: path,label")
        for row_num, row in enumerate(reader, start=2):
            raw_path = (row.get("path") or "").strip().strip('"')
            raw_label = (row.get("label") or "").strip().lower()
            if not raw_path:
                raise ValueError(f"Empty path at CSV row {row_num}")
            if raw_label not in {"real", "fake"}:
                raise ValueError(f"Invalid label at row {row_num}: {raw_label!r}; use real or fake")
            image_path = Path(raw_path)
            if not image_path.is_absolute():
                image_path = (Path.cwd() / image_path).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"CSV row {row_num}: file not found: {image_path}")
            samples.append((image_path, 0 if raw_label == "real" else 1))
    if not samples:
        raise ValueError("Manifest has no samples")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the actual ImageAnalyzer model on labelled files")
    parser.add_argument("--manifest", required=True, type=Path, help="CSV with path,label columns")
    parser.add_argument("--threshold", type=float, default=0.5, help="Raw fake-score threshold for descriptive metrics (default: 0.5)")
    parser.add_argument("--output", type=Path, default=Path("detector_audit_results.csv"), help="Output predictions CSV")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")

    # Import the project's exact production inference path.
    try:
        from app.services.image_analyzer import _predict_image
    except Exception as exc:
        print("Could not import app.services.image_analyzer.", file=sys.stderr)
        print("Run this script from the backend directory with the project venv active.", file=sys.stderr)
        print(f"Import error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    manifest = args.manifest if args.manifest.is_absolute() else (Path.cwd() / args.manifest).resolve()
    samples = parse_manifest(manifest)

    seen_pixels: Dict[str, Tuple[int, Path]] = {}
    rows: List[Dict[str, object]] = []
    duplicate_count = 0

    print(f"Checkpoint currently used by ImageAnalyzer; manifest: {manifest}")
    print(f"Raw fake-score threshold: {args.threshold:.4f} (descriptive only; not calibrated)\n")

    for image_path, label in samples:
        with Image.open(image_path) as opened:
            opened.load()
            # Match production ImageAnalyzer exactly: RGB conversion, no extra EXIF rotation.
            image = opened.convert("RGB")
            width, height = image.size
            p_hash = pixel_digest(image)
            f_hash = sha256_file(image_path)
            scores = _predict_image(image)

        if p_hash in seen_pixels:
            old_label, old_path = seen_pixels[p_hash]
            if old_label != label:
                raise ValueError(
                    "Identical decoded pixels have conflicting labels:\n"
                    f"  {old_path} (label={'real' if old_label == 0 else 'fake'})\n"
                    f"  {image_path} (label={'real' if label == 0 else 'fake'})"
                )
            duplicate_count += 1
            print(f"DUPLICATE (excluded from metrics): {image_path} == {old_path}")
            continue

        seen_pixels[p_hash] = (label, image_path)
        fake_score = float(scores["fake"])
        real_score = float(scores["real"])
        predicted = 1 if fake_score >= args.threshold else 0
        rows.append({
            "path": str(image_path),
            "label": "fake" if label else "real",
            "predicted": "fake" if predicted else "real",
            "real_score": real_score,
            "fake_score": fake_score,
            "threshold": args.threshold,
            "width": width,
            "height": height,
            "file_sha256": f_hash,
            "pixel_sha256": p_hash,
        })
        print(
            f"{image_path.name}: true={'FAKE' if label else 'REAL':4s} "
            f"pred={'FAKE' if predicted else 'REAL':4s} "
            f"real={real_score * 100:7.3f}% fake={fake_score * 100:7.3f}%"
        )

    if not rows:
        raise ValueError("All samples were duplicates; no metrics can be calculated")

    tp = sum(r["label"] == "fake" and r["predicted"] == "fake" for r in rows)
    tn = sum(r["label"] == "real" and r["predicted"] == "real" for r in rows)
    fp = sum(r["label"] == "real" and r["predicted"] == "fake" for r in rows)
    fn = sum(r["label"] == "fake" and r["predicted"] == "real" for r in rows)
    n_real = tn + fp
    n_fake = tp + fn
    total = len(rows)

    accuracy = (tp + tn) / total
    fpr = fp / n_real if n_real else float("nan")
    fnr = fn / n_fake if n_fake else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / n_fake if n_fake else float("nan")

    print("\n=== CONFUSION MATRIX ===")
    print("                 predicted REAL   predicted FAKE")
    print(f"actual REAL      {tn:14d}   {fp:14d}")
    print(f"actual FAKE      {fn:14d}   {tp:14d}")
    print("\n=== METRICS ON THIS MANIFEST ONLY ===")
    print(f"Unique images: {total} (real={n_real}, fake={n_fake}); duplicate files excluded={duplicate_count}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}" if precision == precision else "Precision: N/A")
    print(f"Recall:    {recall:.4f}" if recall == recall else "Recall: N/A")
    print(f"False-positive rate (real called fake): {fpr:.4f}" if fpr == fpr else "False-positive rate: N/A (no real samples)")
    print(f"False-negative rate (fake called real): {fnr:.4f}" if fnr == fnr else "False-negative rate: N/A (no fake samples)")

    if n_real < 100 or n_fake < 100:
        print("\nWARNING: fewer than 100 unique images in at least one class. These metrics are a small-sample audit, not a reliable generalization estimate.")

    output = args.output if args.output.is_absolute() else (Path.cwd() / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-image results saved to: {output}")
    print("No model weights, project source files, or decision thresholds were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
