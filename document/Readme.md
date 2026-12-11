# Handwritten Document Scanner

You give it a photo of a handwritten page. It cleans the image, reads the
handwriting, lets you fix mistakes, and saves the text as a file.
Everything runs on your computer. No paid APIs.

    Photo -> scanner.py -> ocr.py -> app.py (you edit) -> export.py -> files

## 1. Tools we used

| Tool          | What it does here                         |
| ------------- | ----------------------------------------- |
| Python        | The programming language                  |
| OpenCV        | Finds the page, straightens and cleans it |
| NumPy         | Works with images as grids of numbers     |
| Pillow        | Opens photos and fixes sideways rotation  |
| PyTorch       | Runs the AI model                         |
| Transformers  | Downloads and loads TrOCR                 |
| TrOCR         | The AI model that reads handwriting       |
| sentencepiece | Text helper needed by some TrOCR models   |
| Streamlit     | Makes the web page interface              |
| ReportLab     | Creates PDF pages                         |
| pypdf         | Puts the hidden text layer on the picture |
| python-docx   | Creates Word files                        |

## 2. Files

| File               | Job                                   |
| ------------------ | ------------------------------------- |
| `scanner.py`       | Clean and flatten the photo           |
| `ocr.py`           | Read the handwriting                  |
| `export.py`        | Save TXT, PDF, DOCX, searchable PDF   |
| `app.py`           | The web page that connects everything |
| `test_scanner.py`  | Test the scanner alone                |
| `test_ocr.py`      | Test scanner and OCR together         |
| `requirements.txt` | Libraries to install                  |
| `samples/`         | Your input photos                     |
| `output/`          | Results from the test scripts         |

## 3. What happens, step by step

### A. Scanning (`scanner.py`)

1. `load_image` opens the photo and turns it upright.
2. `resize_image` makes a smaller copy, so detection is faster.
3. `to_gray_blur` removes color and small noise.
4. `detect_edges` marks sharp changes in brightness.
5. `find_document_contour` looks for a large four-corner shape.
6. `find_page` tries edges first, then looks for a bright area (the paper).
7. `order_corners` sorts corners: top-left, top-right, bottom-right, bottom-left.
8. `four_point_transform` turns the slanted page into a flat rectangle.
9. `remove_shadows` evens out the lighting.
10. `enhance` raises contrast and makes a black-and-white copy.
11. `scan_document` runs these in order. If no page is found, it warns and
    returns the original photo.

### B. Reading (`ocr.py`)

TrOCR can read only **one line at a time**, so:

1. `find_lines` cuts the page into line pictures.
2. `load_model` loads TrOCR once and reuses it.
3. `recognize_line` reads a line and gives a confidence score.
4. `clean_line` removes stray symbols and extra spaces.
5. `merge_lines` joins sentences that wrap onto the next line.
6. `recognize_text` runs all of this and adds warnings for doubtful lines.

Confidence is the model's own guess. A high score can still be wrong.

### C. Saving (`export.py`)

- `save_txt` writes plain text.
- `save_pdf` makes a typed PDF.
- `save_docx` makes a Word file.
- `save_searchable_pdf` shows the scan picture with invisible text on top,
  so Ctrl+F can find words.

### D. The app (`app.py`)

1. You upload a photo.
2. `process` scans and reads it.
3. The page shows the original, the clean scan and the text side by side.
4. You correct the text and press Ctrl+Enter.
5. You click a download button.

The result is remembered, so the AI does not read the page again on every click.

## 4. What we did, and problems we solved

- **Part 1:** built the scanner.
  - "File not found": the photo was not in `samples/`.
  - "No document found": the picture showed only paper, with no edges.
    The test scripts and app now clean the whole image in that case.
  - Speckles from writing on the back of the page: we changed the
    black-and-white settings.
- **Part 2:** built the OCR.
  - `test_ocr.py` was missing, so we created it.
  - The large model read our test page better than the base model.
  - Two lines were joined by mistake: we made `merge_lines` stricter.
- **Part 3:** built the exports and the web app.

## 5. How to run

Open `cmd` in the project folder:

    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Install is only needed the first time. Press Ctrl+C to stop the app.

## 6. Settings you can try

| Setting                     | Where        | Effect                                         |
| --------------------------- | ------------ | ---------------------------------------------- |
| `MODEL_NAME`                | `ocr.py`     | `large`: usually more accurate. `base`: faster |
| `LOW_CONFIDENCE`            | `ocr.py`     | Higher value gives more warnings               |
| `40` in `adaptiveThreshold` | `scanner.py` | Lower keeps faint writing, more dots           |

## 7. Limits

- Works best with clear English handwriting.
- Always check names and numbers.
- PDF exports support Western characters only; others show as `?`.

## 8. Testing checklist

- [ ] Page on a dark table is straightened
- [ ] Cropped page shows a warning and is still read
- [ ] Text edits appear in the downloads
- [ ] TXT, PDF and Word files open
- [ ] Ctrl+F works in the searchable PDF
