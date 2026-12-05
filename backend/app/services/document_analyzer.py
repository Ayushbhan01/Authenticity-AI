"""PDF/DOCX/TXT forensics with optional OCR and pluggable ML detectors.

PDF-specific behavior:
- extracts text, embedded images, metadata, annotations, signatures and revision hints;
- OCRs image-only pages when Tesseract is installed;
- sends large/full-page embedded raster images to the project's existing ImageAnalyzer;
- supports optional Hugging Face text and image-manipulation classifiers via environment vars.

Important: AI-text/image detector outputs are model scores, not calibrated probabilities.
OCR, ELA and PDF structure checks are supporting evidence, not proof of AI use or tampering.
"""
from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageChops, ImageStat

logger = logging.getLogger(__name__)

MAX_PDF_PAGES = 80
MAX_OCR_PAGES = 30
MAX_EXTRACTED_CHARS = 1_000_000
MAX_IMAGE_ANALYSES = 16
MIN_IMAGE_PIXELS = 40_000
MIN_IMAGE_PAGE_COVERAGE = 0.06
FULL_PAGE_IMAGE_COVERAGE = 0.70
MAX_RASTER_PIXELS = 80_000_000
OCR_DPI = int(os.getenv("PDF_OCR_DPI", "180"))
OCR_LANG = os.getenv("PDF_OCR_LANG", "eng")

_TEXT_MODEL = None
_TEXT_TOKENIZER = None
_TEXT_LABEL_ID = None
_TEXT_MODEL_NAME = None
_TEXT_MODEL_ERROR = None

_MANIP_MODEL = None
_MANIP_PROCESSOR = None
_MANIP_LABEL_ID = None
_MANIP_MODEL_NAME = None
_MANIP_MODEL_ERROR = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _evidence(
    evidence_id: str,
    title: str,
    category: str,
    severity: str,
    description: str,
    technical_details: str = "",
) -> Dict[str, Any]:
    return {
        "id": evidence_id,
        "title": title,
        "category": category,
        "severity": severity,
        "description": description,
        "technical_details": str(technical_details)[:2500],
    }


def _text_chunks(text: str, words_per_chunk: int = 350, max_chunks: int = 8) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]
    return chunks[:max_chunks]


def _load_text_detector():
    """Load only a user-configured text detector; never silently pick an old GPT-2 detector."""
    global _TEXT_MODEL, _TEXT_TOKENIZER, _TEXT_LABEL_ID, _TEXT_MODEL_NAME, _TEXT_MODEL_ERROR
    model_name = os.getenv("AI_TEXT_DETECTOR_MODEL", "").strip()
    if not model_name:
        return None
    if _TEXT_MODEL is not None and _TEXT_MODEL_NAME == model_name:
        return _TEXT_MODEL, _TEXT_TOKENIZER, _TEXT_LABEL_ID
    if _TEXT_MODEL_ERROR and _TEXT_MODEL_NAME == model_name:
        raise RuntimeError(_TEXT_MODEL_ERROR)

    _TEXT_MODEL_NAME = model_name
    try:
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
        id2label = {int(k): str(v) for k, v in config.id2label.items()}
        configured_label = os.getenv("AI_TEXT_DETECTOR_AI_LABEL", "").strip().lower()
        candidates = [idx for idx, label in id2label.items() if label.strip().lower() == configured_label] if configured_label else []
        if not candidates:
            candidates = [
                idx for idx, label in id2label.items()
                if any(token in label.lower() for token in ("ai", "fake", "generated", "machine"))
            ]
        if len(candidates) != 1:
            raise ValueError(
                "Cannot identify exactly one AI class in model id2label. Set AI_TEXT_DETECTOR_AI_LABEL to the exact label. "
                f"Available labels: {id2label}"
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        _TEXT_MODEL = (model, device)
        _TEXT_TOKENIZER = tokenizer
        _TEXT_LABEL_ID = candidates[0]
        return _TEXT_MODEL, _TEXT_TOKENIZER, _TEXT_LABEL_ID
    except Exception as exc:
        _TEXT_MODEL_ERROR = f"{type(exc).__name__}: {exc}"
        logger.exception("Could not load configured AI-text detector %s", model_name)
        raise RuntimeError(_TEXT_MODEL_ERROR) from exc


def _predict_ai_text(text: str) -> Optional[Dict[str, Any]]:
    model_config = os.getenv("AI_TEXT_DETECTOR_MODEL", "").strip()
    if not model_config:
        return None
    words = len(text.split())
    min_words = int(os.getenv("AI_TEXT_MIN_WORDS", "120"))
    if words < min_words:
        return {"available": False, "reason": f"Text too short ({words} words; minimum {min_words}).", "word_count": words}

    import torch
    (model, device), tokenizer, label_id = _load_text_detector()
    chunks = _text_chunks(text)
    scores: List[float] = []
    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probability = torch.softmax(logits, dim=-1)[0, label_id].item()
        scores.append(_safe_float(probability))
    if not scores:
        return {"available": False, "reason": "No usable text chunks.", "word_count": words}
    return {
        "available": True,
        "score": mean(scores),
        "chunk_scores": scores,
        "chunks_analyzed": len(scores),
        "word_count": words,
        "model": model_config,
        "label_id": label_id,
        "semantics": "Configured text-classifier softmax output; not calibrated and not proof of AI authorship.",
    }


def _load_manipulation_detector():
    """Optional user-configured image manipulation classifier.

    Requires AI_MANIPULATION_DETECTOR_MODEL and AI_MANIPULATION_LABEL (exact id2label).
    """
    global _MANIP_MODEL, _MANIP_PROCESSOR, _MANIP_LABEL_ID, _MANIP_MODEL_NAME, _MANIP_MODEL_ERROR
    model_name = os.getenv("AI_MANIPULATION_DETECTOR_MODEL", "").strip()
    if not model_name:
        return None
    if _MANIP_MODEL is not None and _MANIP_MODEL_NAME == model_name:
        return _MANIP_MODEL, _MANIP_PROCESSOR, _MANIP_LABEL_ID
    if _MANIP_MODEL_ERROR and _MANIP_MODEL_NAME == model_name:
        raise RuntimeError(_MANIP_MODEL_ERROR)

    _MANIP_MODEL_NAME = model_name
    try:
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

        configured_label = os.getenv("AI_MANIPULATION_LABEL", "").strip().lower()
        if not configured_label:
            raise ValueError("Set AI_MANIPULATION_LABEL to the exact manipulation class label from the model card.")
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
        id2label = {int(k): str(v) for k, v in config.id2label.items()}
        matching = [idx for idx, label in id2label.items() if label.strip().lower() == configured_label]
        if len(matching) != 1:
            raise ValueError(f"AI_MANIPULATION_LABEL must exactly match one id2label value. Available labels: {id2label}")
        processor = AutoImageProcessor.from_pretrained(model_name, trust_remote_code=False)
        model = AutoModelForImageClassification.from_pretrained(model_name, trust_remote_code=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        _MANIP_MODEL = (model, device)
        _MANIP_PROCESSOR = processor
        _MANIP_LABEL_ID = matching[0]
        return _MANIP_MODEL, _MANIP_PROCESSOR, _MANIP_LABEL_ID
    except Exception as exc:
        _MANIP_MODEL_ERROR = f"{type(exc).__name__}: {exc}"
        logger.exception("Could not load configured image-manipulation model %s", model_name)
        raise RuntimeError(_MANIP_MODEL_ERROR) from exc


def _predict_manipulation(image: Image.Image) -> Optional[Dict[str, Any]]:
    model_config = os.getenv("AI_MANIPULATION_DETECTOR_MODEL", "").strip()
    if not model_config:
        return None
    import torch
    (model, device), processor, label_id = _load_manipulation_detector()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        score = torch.softmax(logits, dim=-1)[0, label_id].item()
    return {
        "available": True,
        "score": _safe_float(score),
        "model": model_config,
        "label_id": label_id,
        "semantics": "Configured manipulation-class softmax output; not calibrated and not proof of tampering.",
    }


def _ocr_image(image: Image.Image) -> Dict[str, Any]:
    try:
        import pytesseract
        tess_cmd = os.getenv("TESSERACT_CMD", "").strip()
        if tess_cmd:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
        data = pytesseract.image_to_data(
            image.convert("RGB"),
            lang=OCR_LANG,
            config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )
        tokens: List[str] = []
        confidences: List[float] = []
        for token, confidence in zip(data.get("text", []), data.get("conf", [])):
            token = str(token).strip()
            if token:
                tokens.append(token)
            try:
                value = float(confidence)
                if value >= 0:
                    confidences.append(value)
            except (TypeError, ValueError):
                pass
        return {
            "available": True,
            "text": " ".join(tokens),
            "word_count": len(tokens),
            "mean_confidence": round(mean(confidences), 2) if confidences else None,
            "engine": "Tesseract OCR",
        }
    except Exception as exc:
        return {"available": False, "text": "", "word_count": 0, "error": f"{type(exc).__name__}: {exc}"}


def _ela_metrics(image_bytes: bytes) -> Optional[Dict[str, float]]:
    """Return descriptive JPEG recompression-difference metrics, never a verdict."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as src:
            if (src.format or "").upper() != "JPEG":
                return None
            original = src.convert("RGB")
            buffer = io.BytesIO()
            original.save(buffer, format="JPEG", quality=90)
            buffer.seek(0)
            with Image.open(buffer) as recompressed:
                diff = ImageChops.difference(original, recompressed.convert("RGB"))
                stats = ImageStat.Stat(diff)
                mean_diff = mean(stats.mean)
                extrema = diff.getextrema()
                max_diff = max(channel[1] for channel in extrema)
                return {"mean_absolute_difference": round(mean_diff, 4), "max_channel_difference": float(max_diff)}
    except Exception:
        logger.debug("ELA descriptive metrics failed", exc_info=True)
        return None


def _analyze_with_project_image_model(image_bytes: bytes, extension: str) -> Dict[str, Any]:
    """Reuse app.services.image_analyzer instead of duplicating its ConvNeXt loader."""
    suffix = extension.lower().lstrip(".") or "jpg"
    if suffix not in {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"}:
        suffix = "jpg"
    try:
        from app.services.image_analyzer import ImageAnalyzer
        with tempfile.TemporaryDirectory(prefix="pdf_page_image_") as temp_dir:
            image_path = Path(temp_dir) / f"embedded_image.{suffix}"
            image_path.write_bytes(image_bytes)
            analysis, evidence = ImageAnalyzer.analyze(image_path, {})
            return {"result": analysis, "evidence": evidence}
    except Exception as exc:
        logger.exception("Existing image analyzer could not process embedded PDF image")
        return {"result": {"ai_model_available": False, "analysis_error": f"{type(exc).__name__}: {exc}"}, "evidence": []}


class DocumentAnalyzer:
    AI_GENERATOR_TERMS = (
        "chatgpt", "openai", "claude", "anthropic", "gemini", "copilot",
        "midjourney", "dall-e", "dalle", "stable diffusion", "comfyui",
        "automatic1111", "novelai", "adobe firefly",
    )
    AI_EDIT_TERMS = (
        "adobe firefly", "generative fill", "generative expand", "generative remove",
        "photoshop generative", "canva magic edit", "magic edit", "magic eraser",
        "ai inpainting", "ai outpainting", "generative erase",
    )

    @staticmethod
    def _find_terms(values: Dict[str, str], terms: Tuple[str, ...]) -> List[str]:
        haystack = " | ".join(v for v in values.values() if v).lower()
        return [term for term in terms if term in haystack]

    @staticmethod
    def analyze(file_path: Path, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        path = Path(file_path)
        evidence: List[Dict[str, Any]] = []
        result: Dict[str, Any] = {
            "ai_generation_score": 0.0,
            "manipulation_score": 0.0,
            "ai_model_available": False,
            "manipulation_model_available": False,
            "ai_text_detector_available": False,
            "ocr_available": False,
            "pdf_image_classifier_available": False,
            "pdf_image_component_max_ai_score": None,
            "pdf_page_image_results": [],
            "score_semantics": "No configured document text or manipulation model by default. Any image/text classifier score is uncalibrated and not proof.",
            "analysis_engine": "PDF structure + image extraction + optional OCR + existing image classifier",
            "file_sha256": None,
            "document_format_check": {},
        }

        try:
            if not path.is_file():
                raise FileNotFoundError(f"Document not found: {path}")
            raw = path.read_bytes()
            result["file_sha256"] = hashlib.sha256(raw).hexdigest()
            extension = path.suffix.lower()

            if extension == ".pdf":
                DocumentAnalyzer._inspect_pdf(path, raw, metadata or {}, result, evidence)
            elif extension == ".docx":
                extracted_text = DocumentAnalyzer._inspect_docx(raw, result, evidence)
                DocumentAnalyzer._run_optional_text_detector(extracted_text, result, evidence)
            elif extension == ".txt":
                extracted_text = raw.decode("utf-8-sig", errors="replace")
                result["document_format_check"] = {
                    "characters": len(extracted_text),
                    "words": len(extracted_text.split()),
                    "lines": len(extracted_text.splitlines()),
                    "text_extracted": bool(extracted_text.strip()),
                }
                evidence.append(_evidence(
                    "DOC_EVID_TEXT_STATS", "Text statistics extracted", "Document Content", "Informational",
                    "Text was extracted. Text length and writing style alone do not prove AI authorship.",
                    str(result["document_format_check"]),
                ))
                DocumentAnalyzer._run_optional_text_detector(extracted_text, result, evidence)
            else:
                raise ValueError(f"Unsupported document extension: {extension}")

        except Exception as exc:
            logger.exception("Document inspection failed for %s", path.name)
            result["analysis_error"] = f"{type(exc).__name__}: {exc}"
            evidence.append(_evidence(
                "DOC_EVID_ERROR", "Document inspection failed", "System", "Informational",
                "The file could not be fully inspected; no authenticity conclusion is available.", result["analysis_error"],
            ))

        return result, evidence

    @staticmethod
    def _run_optional_text_detector(text: str, result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> None:
        model_name = os.getenv("AI_TEXT_DETECTOR_MODEL", "").strip()
        if not model_name:
            result["ai_text_detector_available"] = False
            result["ai_text_detector_status"] = "Not configured"
            return
        try:
            prediction = _predict_ai_text(text)
            if not prediction or not prediction.get("available"):
                result["ai_text_detector_available"] = False
                result["ai_text_detector_status"] = (prediction or {}).get("reason", "Not enough text")
                evidence.append(_evidence(
                    "DOC_EVID_AI_TEXT_INSUFFICIENT", "AI-text model not run", "AI Writing", "Informational",
                    "The configured text detector did not run because the document did not meet its minimum text requirements.",
                    str(result["ai_text_detector_status"]),
                ))
                return
            score = _safe_float(prediction.get("score"))
            result["ai_text_detector_available"] = True
            result["ai_text_generation_score"] = score
            result["ai_text_detector_details"] = {k: v for k, v in prediction.items() if k != "chunk_scores"}
            result["ai_generation_score"] = max(_safe_float(result.get("ai_generation_score")), score)
            result["ai_model_available"] = True
            evidence.append(_evidence(
                "DOC_EVID_AI_TEXT_MODEL", "Configured AI-writing classifier completed", "AI Writing", "Informational",
                "A user-configured text classifier returned a score. Text detectors can be wrong across languages, genres and newer models; this is not proof of AI authorship.",
                f"Model={model_name}; AI-class score={score:.4f}; words={prediction.get('word_count')}; chunks={prediction.get('chunks_analyzed')}",
            ))
        except Exception as exc:
            result["ai_text_detector_available"] = False
            result["ai_text_detector_status"] = f"{type(exc).__name__}: {exc}"
            evidence.append(_evidence(
                "DOC_EVID_AI_TEXT_MODEL_UNAVAILABLE", "Configured AI-text detector unavailable", "System", "Informational",
                "The configured AI-writing model did not produce a result. No AI-writing conclusion was made.",
                result["ai_text_detector_status"],
            ))

    @staticmethod
    def _inspect_pdf(path: Path, raw: bytes, supplied_metadata: Dict[str, Any], result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> None:
        if not raw.startswith(b"%PDF-"):
            raise ValueError("PDF extension but missing %PDF- header")

        from pypdf import PdfReader
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF is encrypted; a password is required")

        info = reader.metadata
        metadata_values: Dict[str, str] = {}
        if info:
            for key, label in (
                ("/Producer", "producer"), ("/Creator", "creator"), ("/Author", "author"),
                ("/Title", "title"), ("/Subject", "subject"), ("/Keywords", "keywords"),
                ("/CreationDate", "creation_date"), ("/ModDate", "modification_date"),
            ):
                value = info.get(key)
                if value is not None:
                    metadata_values[label] = str(value).strip()
        try:
            xmp = reader.xmp_metadata
            if xmp:
                for attr, label in (("creator_tool", "xmp_creator_tool"), ("pdf_producer", "xmp_pdf_producer"), ("dc_creator", "xmp_dc_creator")):
                    value = getattr(xmp, attr, None)
                    if value:
                        metadata_values[label] = str(value).strip()
        except Exception:
            logger.debug("XMP extraction failed", exc_info=True)

        for source_key, target_key in (("Producer / Creator", "supplied_producer_creator"), ("Author", "supplied_author")):
            value = supplied_metadata.get(source_key)
            if value and str(value).strip().lower() not in {"not available", "unknown", "none", "n/a"}:
                metadata_values[target_key] = str(value).strip()

        generator_hits = DocumentAnalyzer._find_terms(metadata_values, DocumentAnalyzer.AI_GENERATOR_TERMS)
        edit_hits = DocumentAnalyzer._find_terms(metadata_values, DocumentAnalyzer.AI_EDIT_TERMS)
        eof_count = raw.count(b"%%EOF")
        incremental_updates = max(0, eof_count - 1)

        page_count = len(reader.pages)
        chars_extracted = 0
        words_extracted = 0
        pages_with_text = 0
        annotations_count = 0
        signature_fields = 0
        try:
            attachments = reader.attachments
            attachment_count = len(attachments) if attachments else 0
        except Exception:
            attachment_count = 0
        try:
            for field in (reader.get_fields() or {}).values():
                if str(field.get("/FT", "")) == "/Sig":
                    signature_fields += 1
        except Exception:
            pass

        # PyMuPDF does extraction/rendering without Poppler; Tesseract is separate and optional.
        full_page_scores: List[float] = []
        component_scores: List[float] = []
        manipulation_scores: List[float] = []
        ai_text_content: List[str] = []
        page_results: List[Dict[str, Any]] = []
        analyzed_image_count = 0
        unique_image_hashes = set()
        ocr_pages = 0
        ocr_errors: List[str] = []
        mupdf_available = False

        try:
            import pymupdf
            doc = pymupdf.open(str(path))
            mupdf_available = True
            for page_index in range(min(len(doc), MAX_PDF_PAGES)):
                page = doc[page_index]
                page_text = page.get_text("text") or ""
                if page_text.strip():
                    pages_with_text += 1
                    remaining = MAX_EXTRACTED_CHARS - chars_extracted
                    clipped = page_text[:max(0, remaining)]
                    chars_extracted += len(clipped)
                    words_extracted += len(clipped.split())
                    ai_text_content.append(clipped)
                try:
                    if page_index < len(reader.pages):
                        annotations_count += len(reader.pages[page_index].get("/Annots") or [])
                except Exception:
                    pass

                page_area = max(1.0, float(page.rect.width * page.rect.height))
                page_had_text = bool(page_text.strip())
                page_images = page.get_images(full=True) or []
                page_ocr_text = ""

                for image_index, image_info in enumerate(page_images, 1):
                    if analyzed_image_count >= MAX_IMAGE_ANALYSES:
                        break
                    xref = int(image_info[0])
                    if xref <= 0:
                        continue
                    try:
                        image_rects = page.get_image_rects(xref) or []
                        coverage = min(1.0, sum(max(0.0, r.width * r.height) for r in image_rects) / page_area)
                        extracted = doc.extract_image(xref)
                        image_bytes = extracted.get("image", b"")
                        width = int(extracted.get("width", 0))
                        height = int(extracted.get("height", 0))
                        image_hash = hashlib.sha256(image_bytes).hexdigest() if image_bytes else ""
                        if not image_bytes or image_hash in unique_image_hashes:
                            continue
                        if width <= 0 or height <= 0 or width * height < MIN_IMAGE_PIXELS or width * height > MAX_RASTER_PIXELS:
                            continue
                        if coverage < MIN_IMAGE_PAGE_COVERAGE and (not image_rects or width < 350 or height < 350):
                            continue
                        unique_image_hashes.add(image_hash)
                        image_result = _analyze_with_project_image_model(image_bytes, extracted.get("ext", "jpg"))
                        model_result = image_result.get("result", {})
                        model_available = model_result.get("ai_model_available") is True
                        image_score = _safe_float(model_result.get("ai_generation_score"))
                        is_full_page = coverage >= FULL_PAGE_IMAGE_COVERAGE
                        if model_available:
                            analyzed_image_count += 1
                            if is_full_page:
                                full_page_scores.append(image_score)
                            else:
                                component_scores.append(image_score)
                        else:
                            analyzed_image_count += 1

                        # A second, optional classifier may target tampered/manipulated images.
                        manipulation_result = None
                        manipulation_error = None
                        try:
                            with Image.open(io.BytesIO(image_bytes)) as pil_image:
                                pil_image.load()
                                try:
                                    manipulation_result = _predict_manipulation(pil_image)
                                    if manipulation_result and manipulation_result.get("available") and is_full_page:
                                        manipulation_scores.append(_safe_float(manipulation_result.get("score")))
                                except Exception as exc:
                                    manipulation_error = f"{type(exc).__name__}: {exc}"
                                    logger.warning("Optional manipulation model unavailable: %s", manipulation_error)
                                ela = _ela_metrics(image_bytes)
                        except Exception as exc:
                            ela = None
                            logger.debug("Embedded image diagnostic failed: %s", exc)

                        page_item = {
                            "page": page_index + 1,
                            "image_index": image_index,
                            "width": width,
                            "height": height,
                            "extension": extracted.get("ext"),
                            "page_coverage": round(coverage, 4),
                            "full_page_component": is_full_page,
                            "ai_model_available": model_available,
                            "ai_generation_score": round(image_score, 6) if model_available else None,
                            "image_sha256": image_hash,
                            "manipulation_model_available": bool(manipulation_result and manipulation_result.get("available")),
                            "manipulation_score": _safe_float(manipulation_result.get("score")) if manipulation_result and manipulation_result.get("available") else None,
                            "ela_metrics": ela,
                            "manipulation_model_error": manipulation_error,
                        }
                        page_results.append(page_item)
                        detail = (
                            f"page={page_index + 1}; image={image_index}; {width}x{height}; coverage={coverage:.3f}; "
                            f"full_page={is_full_page}; image_model_available={model_available}; ai_class_score={image_score:.4f}"
                        )
                        if model_available:
                            evidence.append(_evidence(
                                "DOC_EVID_PDF_PAGE_IMAGE_AI", "Embedded PDF image screened by the existing AI-image model",
                                "AI Generation", "Informational",
                                "The existing ConvNeXt image classifier examined an embedded PDF raster image. A component-image score does not mean the entire PDF was AI-generated; the model score is not calibrated.",
                                detail,
                            ))
                        else:
                            model_error = model_result.get("model_error") or model_result.get("analysis_error") or "Model result unavailable"
                            evidence.append(_evidence(
                                "DOC_EVID_PDF_IMAGE_MODEL_UNAVAILABLE", "Embedded PDF image extracted; AI-image model unavailable",
                                "System", "Informational",
                                "The PDF image was extracted, but the project's trained image classifier did not return a score. Check its checkpoint and dependencies.",
                                f"{detail}; error={model_error}",
                            ))
                        if manipulation_result and manipulation_result.get("available"):
                            evidence.append(_evidence(
                                "DOC_EVID_PDF_MANIPULATION_MODEL", "Configured image-manipulation model completed",
                                "Manipulation", "Informational",
                                "A separately configured manipulation classifier returned a score. It detects the model's trained manipulation class, not necessarily AI editing specifically.",
                                f"Model={manipulation_result.get('model')}; score={manipulation_result.get('score')}",
                            ))
                        elif ela:
                            evidence.append(_evidence(
                                "DOC_EVID_PDF_JPEG_RECOMPRESSION_PROFILE", "JPEG recompression-difference metrics recorded",
                                "Forensic Limitation", "Informational",
                                "Descriptive ELA-style metrics were recorded. Recompression, resizing and export can change these values; they are not a tampering score.",
                                str(ela),
                            ))
                    except Exception as exc:
                        logger.debug("PDF embedded image extraction failed on page %d: %s", page_index + 1, exc, exc_info=True)

                # OCR only pages where native text extraction returned almost nothing.
                if not page_had_text and page_index < MAX_OCR_PAGES:
                    try:
                        scale = OCR_DPI / 72.0
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
                        rendered = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        ocr = _ocr_image(rendered)
                        if ocr.get("available"):
                            page_ocr_text = str(ocr.get("text", ""))
                            if page_ocr_text.strip():
                                ocr_pages += 1
                                ai_text_content.append(page_ocr_text)
                                words_extracted += int(ocr.get("word_count", 0))
                                chars_extracted += len(page_ocr_text)
                                evidence.append(_evidence(
                                    "DOC_EVID_PDF_OCR_TEXT", "OCR extracted text from an image-only PDF page",
                                    "Document Content", "Informational",
                                    "OCR made page text searchable for optional text screening. OCR can misread text and does not identify AI authorship.",
                                    f"Page={page_index + 1}; words={ocr.get('word_count')}; mean OCR confidence={ocr.get('mean_confidence')}",
                                ))
                        else:
                            ocr_errors.append(str(ocr.get("error", "OCR unavailable")))
                    except Exception as exc:
                        ocr_errors.append(f"{type(exc).__name__}: {exc}")
            doc.close()
        except Exception as exc:
            logger.exception("PyMuPDF document rendering/extraction failed")
            result["pdf_visual_analysis_error"] = f"{type(exc).__name__}: {exc}"
            evidence.append(_evidence(
                "DOC_EVID_PDF_VISUAL_ANALYSIS_UNAVAILABLE", "PDF page/image extraction unavailable", "System", "Informational",
                "Structural PDF checks completed, but visual extraction did not complete. Install the PDF forensics dependencies and retry.",
                result["pdf_visual_analysis_error"],
            ))

        if not mupdf_available:
            result["pdf_visual_analysis_status"] = "PyMuPDF unavailable"

        if full_page_scores:
            result["ai_generation_score"] = max(full_page_scores)
            result["ai_model_available"] = True
            result["pdf_image_classifier_available"] = True
            result["pdf_image_classifier_scope"] = "One or more embedded images cover most of a PDF page"
        elif component_scores:
            result["pdf_image_classifier_available"] = True
            result["pdf_embedded_image_component_scores"] = component_scores
            result["pdf_image_component_max_ai_score"] = max(component_scores)
            # Do not label the entire document generated when only a logo/photo component was analyzed.

        if manipulation_scores:
            result["manipulation_score"] = max(manipulation_scores)
            result["manipulation_model_available"] = True

        combined_text = "\n\n".join(ai_text_content)[:MAX_EXTRACTED_CHARS]
        DocumentAnalyzer._run_optional_text_detector(combined_text, result, evidence)

        # If OCR found nothing, keep this as a diagnostic limitation, not an AI signal.
        result["ocr_available"] = ocr_pages > 0
        result["ocr_pages_processed"] = ocr_pages
        if ocr_errors:
            result["ocr_error"] = " | ".join(ocr_errors[:3])[:1000]
        result["pdf_page_image_results"] = page_results
        result["pdf_image_count_analyzed"] = analyzed_image_count
        result["pdf_embedded_image_component_max_ai_score"] = result.get("pdf_image_component_max_ai_score")
        result["document_format_check"] = {
            "pdf_header_valid": True,
            "page_count": page_count,
            "eof_markers": eof_count,
            "incremental_update_hints": incremental_updates,
            "pages_with_extractable_text": pages_with_text,
            "ocr_pages_processed": ocr_pages,
            "extracted_characters_including_ocr": chars_extracted,
            "extracted_words_including_ocr": words_extracted,
            "annotations_count": annotations_count,
            "embedded_file_count": attachment_count,
            "signature_fields_present": signature_fields,
            "pdf_visual_extraction_available": mupdf_available,
        }
        result["pdf_metadata"] = metadata_values
        result["pdf_ai_metadata_markers"] = {"generation_terms": generator_hits, "editing_terms": edit_hits}
        result["ai_text_detector_available"] = result.get("ai_text_detector_available", False)

        evidence.append(_evidence(
            "DOC_EVID_PDF_STRUCTURE", "PDF container and document structure inspected", "File Integrity", "Informational",
            "PDF structure, metadata, selectable text, OCR availability, embedded image inventory, annotations, attachments, signatures and EOF markers were inspected. These checks are not proof of authorship or tampering.",
            str(result["document_format_check"]),
        ))
        if chars_extracted == 0:
            evidence.append(_evidence(
                "DOC_EVID_PDF_NO_TEXT", "No extractable or OCR text found", "Document Content", "Informational",
                "No selectable or OCR text was extracted. This is not an AI signal.",
                f"Native text pages={pages_with_text}; OCR pages={ocr_pages}; OCR errors={result.get('ocr_error', 'none')}",
            ))
        else:
            evidence.append(_evidence(
                "DOC_EVID_PDF_TEXT_EXTRACTED", "PDF text extracted", "Document Content", "Informational",
                "Text was extracted natively or by OCR. Text extraction itself does not determine whether writing was AI-generated.",
                f"Characters={chars_extracted}; words={words_extracted}; native text pages={pages_with_text}; OCR pages={ocr_pages}",
            ))
        if incremental_updates:
            evidence.append(_evidence(
                "DOC_EVID_PDF_INCREMENTAL_UPDATES", "PDF incremental-save markers found", "Document History", "Low",
                "Multiple %%EOF markers may indicate incremental saves or appended revisions. They do not identify the editor or prove malicious/AI editing.",
                f"EOF markers={eof_count}; possible additional revisions={incremental_updates}",
            ))
        if annotations_count:
            evidence.append(_evidence(
                "DOC_EVID_PDF_ANNOTATIONS", "PDF annotations present", "Document History", "Informational",
                "PDF annotation objects were found. Ordinary comments/forms also use annotations; their presence does not prove manipulation.",
                f"Annotations={annotations_count}",
            ))
        if attachment_count:
            evidence.append(_evidence(
                "DOC_EVID_PDF_EMBEDDED_FILES", "PDF contains embedded files", "Document Structure", "Informational",
                "Embedded file attachments were found and should be reviewed separately.", f"Attachments={attachment_count}",
            ))
        if signature_fields:
            evidence.append(_evidence(
                "DOC_EVID_PDF_SIGNATURE_FIELD", "PDF signature field present", "Provenance", "Informational",
                "A digital-signature field exists. The field's presence is not signature validation; certificate-chain verification is separate.",
                f"Signature fields={signature_fields}",
            ))
        if generator_hits:
            evidence.append(_evidence(
                "DOC_EVID_LLM_TAG", "Possible AI-generation tool metadata marker", "AI Generation", "Medium",
                "PDF metadata references a known AI tool. Metadata may be copied, modified, or forged and is not proof of AI authorship.",
                ", ".join(generator_hits),
            ))
        else:
            evidence.append(_evidence(
                "DOC_EVID_NO_LLM_TAG", "No explicit AI-generation metadata marker found", "Metadata", "Informational",
                "No known AI-tool marker was found in the inspected PDF metadata. This does not establish human authorship.",
                str(metadata_values)[:1000],
            ))
        if edit_hits:
            evidence.append(_evidence(
                "DOC_EVID_AI_EDIT_TOOL", "Possible AI-editing workflow metadata marker", "AI Editing", "Medium",
                "PDF metadata references a named generative-editing workflow. This is only a review clue, not proof that visible content was edited using AI.",
                ", ".join(edit_hits),
            ))
        if not os.getenv("AI_TEXT_DETECTOR_MODEL", "").strip():
            evidence.append(_evidence(
                "DOC_EVID_AI_TEXT_MODEL_NOT_CONFIGURED", "No AI-writing model configured", "AI Writing", "Informational",
                "OCR/native text is available for inspection, but no suitable AI-writing classifier has been configured. No authorship score was invented.",
                "Set AI_TEXT_DETECTOR_MODEL and AI_TEXT_DETECTOR_AI_LABEL only after validating the chosen model for your language and document type.",
            ))
        if not os.getenv("AI_MANIPULATION_DETECTOR_MODEL", "").strip():
            evidence.append(_evidence(
                "DOC_EVID_MANIPULATION_MODEL_NOT_CONFIGURED", "No trained image-tampering model configured", "Manipulation", "Informational",
                "PDF images were extracted and can be screened by the existing AI-generation classifier, but a separate manipulation/tampering model is not configured. ELA metrics are diagnostic only.",
                "Set AI_MANIPULATION_DETECTOR_MODEL and AI_MANIPULATION_LABEL after selecting and validating a suitable model.",
            ))

    @staticmethod
    def _inspect_docx(raw: bytes, result: Dict[str, Any], evidence: List[Dict[str, Any]]) -> str:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise ValueError("DOCX package lacks word/document.xml")
            document_xml = archive.read("word/document.xml")
            import xml.etree.ElementTree as ET
            root = ET.fromstring(document_xml)
            text_parts = [node.text or "" for node in root.iter() if node.tag.endswith("}t")]
            text = " ".join(text_parts)
            ins_count = document_xml.count(b"<w:ins")
            del_count = document_xml.count(b"<w:del")
            comments_count = 1 if "word/comments.xml" in names else 0
            core_xml = archive.read("docProps/core.xml") if "docProps/core.xml" in names else b""
        result["document_format_check"] = {
            "document_xml_present": True,
            "core_properties_present": bool(core_xml),
            "characters": len(text),
            "words": len(text.split()),
            "tracked_insertions": ins_count,
            "tracked_deletions": del_count,
            "comments_part_present": bool(comments_count),
        }
        evidence.append(_evidence(
            "DOC_EVID_OOXML_STRUCTURE", "DOCX structure and revision markup inspected", "File Integrity", "Informational",
            "The OOXML main document, text and tracked-change markup were inspected. Tracked changes can be ordinary editing and do not identify AI use.",
            str(result["document_format_check"]),
        ))
        return text
