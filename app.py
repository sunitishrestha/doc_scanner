"""Run with: streamlit run app.py"""
import hashlib
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from export import save_docx, save_pdf, save_searchable_pdf, save_txt
from ocr import find_lines, recognize_text
from scanner import enhance, scan_document


def line_boxes(gray):
    """Find where each line crop sits on the page (for the searchable PDF)."""
    boxes = []
    for crop, _ in find_lines(gray):
        found = cv2.matchTemplate(gray, crop, cv2.TM_SQDIFF)
        x, y = cv2.minMaxLoc(found)[2]  # position of the exact match
        boxes.append((x, y, crop.shape[1], crop.shape[0]))
    return boxes


def process(data, suffix):
    """Scan and read one uploaded image."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        result = scan_document(path)

    gray, scan = result["gray"], result["scan"]
    if not result["found"]:  # clean the whole photo instead
        gray, scan = enhance(result["color"])

    job = {"found": result["found"], "scan": scan, "text": "",
           "boxes": [], "warnings": [], "error": None}
    try:
        ocr = recognize_text(gray)
        job["text"], job["warnings"] = ocr["text"], ocr["warnings"]
        job["boxes"] = line_boxes(gray)
    except Exception as error:  # e.g. no internet for the model, low memory
        job["error"] = str(error)
    return job


def export_bytes(save, filename, *args):
    """Run a save function in a temporary folder and return the file's bytes."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / filename
        save(*args, path)
        return path.read_bytes()


st.set_page_config(page_title="Handwriting Scanner", layout="wide")
st.title("Handwriting Scanner")

upload = st.file_uploader("Upload a photo of a page", type=["jpg", "jpeg", "png"])
if upload is None:
    st.stop()

data = upload.getvalue()
key = hashlib.md5(data).hexdigest()

# Streamlit reruns this file on every click, so remember the result
if st.session_state.get("key") != key:
    try:
        with st.spinner("Scanning and reading... the first run is slow."):
            st.session_state.job = process(data, Path(upload.name).suffix)
        st.session_state.key = key
    except Exception as error:
        st.error(f"Could not open or scan this image: {error}")
        st.stop()
job = st.session_state.job

if not job["found"]:
    st.warning("No page edges detected, so the whole image was cleaned.")
if job["error"]:
    st.error(f"OCR failed: {job['error']}. You can type the text yourself.")
    if st.button("Try again"):
        del st.session_state["key"]
        st.rerun()

left, middle, right = st.columns(3)
left.subheader("Original")
left.image(data)
middle.subheader("Cleaned scan")
middle.image(job["scan"])
right.subheader("Text")
text = right.text_area("Correct any mistakes, then press Ctrl+Enter",
                       value=job["text"], height=350, key=f"text_{key}")
for warning in job["warnings"]:
    right.warning(warning)

if not text.strip():
    st.info("Add some text to enable downloads.")
    st.stop()

files = [
    ("TXT", "scan.txt", "text/plain", save_txt, (text,)),
    ("PDF", "scan.pdf", "application/pdf", save_pdf, (text,)),
    ("DOCX", "scan.docx",
     "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
     save_docx, (text,)),
    ("Searchable PDF", "searchable.pdf", "application/pdf",
     lambda t, p: save_searchable_pdf(t, job["scan"], p, job["boxes"]), (text,)),
]
for column, (label, name, mime, save, args) in zip(st.columns(4), files):
    try:
        column.download_button(f"Download {label}", export_bytes(save, name, *args),
                               file_name=name, mime=mime)
    except Exception as error:
        column.error(f"{label} failed: {error}")