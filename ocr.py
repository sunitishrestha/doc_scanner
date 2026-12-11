"""Handwriting OCR with TrOCR, plus text cleanup."""
import math
import re

import cv2
import numpy as np
from PIL import Image

# TrOCR reads ONE line of English text at a time.
#   microsoft/trocr-base-handwritten  : recommended balance (about 1.3 GB)
#   microsoft/trocr-small-handwritten : faster, lighter, less accurate
#   microsoft/trocr-large-handwritten : usually more accurate, slow on CPU
# Do not use the "-printed" or "-stage1" checkpoints for handwriting.
MODEL_NAME = "microsoft/trocr-large-handwritten"
LOW_CONFIDENCE = 0.75  # a starting guess: tune it on your own pages

_model_cache = {}


def load_model(name=MODEL_NAME):
    """Load once and reuse. The first run downloads the model."""
    if name not in _model_cache:
        # Imported here so the rest of this file works without loading PyTorch
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = TrOCRProcessor.from_pretrained(name)
        model = VisionEncoderDecoderModel.from_pretrained(name).to(device)
        model.eval()  # prediction mode, not training
        _model_cache[name] = (processor, model, device)
    return _model_cache[name]


def find_lines(gray):
    """Cut the page into line images. Returns [(crop, right_edge), ...]."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove tiny specks
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(8, int(gray.shape[1] ** 2 * 0.00003))
    keep[0] = False  # label 0 is the background
    ink = np.where(keep[labels], 255, 0).astype(np.uint8)

    # Smear sideways so letters join into words
    kernel = np.ones((1, max(3, gray.shape[1] // 50)), np.uint8)

    def word_boxes():
        contours, _ = cv2.findContours(cv2.dilate(ink, kernel), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours]

    boxes = word_boxes()
    if not boxes:
        return []
    typical = float(np.median([h for _, _, _, h in boxes if h >= 8] or [8]))

    # A very tall box is usually two lines touching (for example a long "y").
    # Cut it where it has the least ink.
    for x, y, w, h in boxes:
        if h > 1.8 * typical:
            rows = ink[y + int(h * 0.3):y + int(h * 0.7), x:x + w].sum(axis=1)
            cut = y + int(h * 0.3) + int(np.argmin(rows))
            ink[cut - 1:cut + 2, x:x + w] = 0
    boxes = word_boxes()

    # Group words into lines, left to right, so sloping lines still work
    lines, small = [], []
    for x, y, w, h in sorted(boxes):
        if h < 0.5 * typical:
            small.append((x, y, w, h))
            continue
        best, best_overlap = None, 0.4
        for line in lines:
            _, ly, _, lh = line[-1]  # compare with the nearest word so far
            overlap = (min(y + h, ly + lh) - max(y, ly)) / min(h, lh)
            if overlap > best_overlap:
                best, best_overlap = line, overlap
        if best is None:
            lines.append([(x, y, w, h)])
        else:
            best.append((x, y, w, h))

    # Give dots and commas back to the closest line
    for x, y, w, h in small:
        center = y + h / 2
        near = [(abs(center - (b[1] + b[3] / 2)), i)
                for i, line in enumerate(lines) for b in line
                if abs(x - (b[0] + b[2])) < 2 * typical]
        if near and min(near)[0] < 0.8 * typical:
            lines[min(near)[1]].append((x, y, w, h))

    results = []
    pad = int(typical * 0.2)
    for line in sorted(lines, key=lambda ln: np.median([b[1] + b[3] / 2 for b in ln])):
        left = max(0, min(b[0] for b in line) - pad)
        top = max(0, min(b[1] for b in line) - pad)
        right = min(gray.shape[1], max(b[0] + b[2] for b in line) + pad)
        bottom = min(gray.shape[0], max(b[1] + b[3] for b in line) + pad)
        results.append((gray[top:bottom, left:right], right))
    return results


def recognize_line(crop, name=MODEL_NAME):
    """Read one line. Returns (text, confidence from 0 to 1)."""
    import torch

    processor, model, device = load_model(name)
    image = Image.fromarray(crop).convert("RGB")
    pixels = processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        out = model.generate(pixels, max_new_tokens=96, num_beams=1,
                             output_scores=True, return_dict_in_generate=True)
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]

    # Average the probability the model gave to each piece it chose
    logs = [torch.log_softmax(score[0], dim=-1)[token].item()
            for score, token in zip(out.scores, out.sequences[0][1:])]
    confidence = math.exp(sum(logs) / len(logs)) if logs else 0.0
    return text, confidence


def clean_line(text):
    """Remove stray symbols and tidy the spacing."""
    text = re.sub(r"[|~^_`\\<>{}•]", " ", text)
    text = " ".join(text.split())  # normalize whitespace
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return text if any(ch.isalnum() for ch in text) else ""


def merge_lines(items):
    """Join wrapped sentences. items = [(text, right_edge), ...]."""
    merged, previous_edge = [], 0
    widest = max((edge for _, edge in items), default=0)
    for text, edge in items:
        if merged:
            last = merged[-1]
            if re.search(r"[A-Za-z]-$", last) and text[0].islower():
                merged[-1] = last[:-1] + text  # re-join a split word
                previous_edge = edge
                continue
            wrapped = (previous_edge >= 0.85 * widest
                       and last[-1] not in ".:!?)"
                       and text[0].islower()
                       and not re.match(r"[\w ]{1,20}:", last)
                       and not re.match(r"[\w ]{1,20}:", text))  # keep "Label:" lines
            if wrapped:
                merged[-1] = last + " " + text
                previous_edge = edge
                continue
        merged.append(text)
        previous_edge = edge
    return "\n".join(merged)


def recognize_text(image, name=MODEL_NAME):
    """Cleaned scan (gray or BGR array) in, dictionary with plain text out."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    items, scores, warnings_list = [], [], []
    for number, (crop, edge) in enumerate(find_lines(image), start=1):
        raw, confidence = recognize_line(crop, name)
        text = clean_line(raw)
        if not text:
            continue
        items.append((text, edge))
        scores.append(confidence)
        if confidence < LOW_CONFIDENCE:
            warnings_list.append(
                f"Line {number} looks unreliable ({confidence:.0%}): {text}")

    if not items:
        warnings_list.append("No text recognized. Check the scan.")
    return {"text": merge_lines(items),
            "confidence": sum(scores) / len(scores) if scores else 0.0,
            "warnings": warnings_list}