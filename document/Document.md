# Project Guide: Handwritten Document Scanner

This guide explains **what** each step does, **why** we need it, **how** it works
and **where** it is in the code.

---

## 1. The problem we are solving

You have notes on paper. A phone photo of them is often tilted, shadowed and
full of background. A computer sees that photo only as colored dots. It does
not know there are words in it.

We want to turn the photo into text that you can edit, search and save.

## 2. Basic ideas you need first

- **Pixel:** one small dot of an image.
- **Image as numbers:** in a gray image each pixel is a number from 0 (black)
  to 255 (white). A color image has three numbers per pixel. OpenCV orders
  them Blue, Green, Red.
- **Library:** ready-made code that we use instead of writing it ourselves.
- **Model:** a program that learned a task from many examples.
- **Pipeline:** steps in a row, where the output of one is the input of the next.

## 3. The whole pipeline

```
   Your photo
       |
   [1] Load and resize                    scanner.py
   [2] Gray and blur                      scanner.py
   [3] Find the page (4 corners)          scanner.py
   [4] Straighten the page                scanner.py
   [5] Remove shadows, improve contrast   scanner.py
       |
       +--> black-and-white image --> shown on screen, searchable PDF
       +--> gray image
              |
   [6] Cut into lines                     ocr.py
   [7] TrOCR reads each line              ocr.py
   [8] Clean up the text                  ocr.py
       |
   [9] You correct mistakes               app.py
   [10] Save as TXT / PDF / Word          export.py
```

**Why three main parts?** Each file has one job. If the text is wrong, you can
check the scan first, then the line pictures, then the model. This makes
finding mistakes much easier.

---

## 4. Part 1: Scanning (`scanner.py`)

### Step 1: Load and resize

- **Where:** `load_image`, `resize_image`
- **Why:** phones may save photos sideways. Large photos are also slow to
  search and full of tiny details.
- **How:** Pillow reads the rotation note in the photo (EXIF) and turns it
  upright. We then make a copy 800 pixels high and remember the `scale`.

### Step 2: Gray and blur

- **Where:** `to_gray_blur`
- **Why:** finding a page needs brightness, not color. Table texture could be
  mistaken for edges.
- **How:** `cvtColor` makes it gray. Gaussian blur mixes each pixel with its
  neighbors in a 5 x 5 area, so tiny dots fade.

### Step 3: Find the page

- **Where:** `detect_edges`, `find_document_contour`, `find_page`
- **Why:** to cut away the table, we must know where the paper is.
- **How, first method:**
  - **Canny** marks places where brightness changes sharply. A change above
    150 is an edge. Below 50 is ignored. In between counts only if it connects
    to a strong edge.
  - **Closing** fills small gaps in the outline.
  - **Contours** are outlines of shapes. We check the biggest first and keep
    one with 4 corners, no inward corner, and at least 20% of the image.
- **How, backup method:** **Otsu thresholding** picks a brightness value that
  separates bright paper from a darker background. We take the largest bright
  area and look for its 4 corners.

### Step 4: Straighten the page

- **Where:** `order_corners`, `four_point_transform`
- **Why:** a photo taken at an angle makes the page look slanted, which makes
  reading harder.
- **How:** we sort the corners in a fixed order. Then
  `getPerspectiveTransform` calculates a 3 x 3 matrix (a table of numbers)
  that maps the slanted shape onto a rectangle. `warpPerspective` moves the
  pixels. We use the full-size photo here to keep detail, then trim 8 pixels
  from each side.

### Step 5: Clean the image

- **Where:** `remove_shadows`, `enhance`
- **Why:** shadows and faint ink confuse both people and computers.
- **How:**
  1. **Dilate** and **median blur** erase the thin writing, leaving only the
     paper and its shadows.
  2. **Divide** the page by that background, so shadowed paper becomes white.
  3. **CLAHE** improves contrast in small areas one by one.
  4. **Adaptive threshold** makes each pixel black or white by comparing it
     with its neighbors. This works better than one limit for the whole page
     when lighting is uneven.

**If no page is found**, `scan_document` warns and returns the original. The
app and test scripts then run Step 5 on the whole image.

---

## 5. Part 2: Reading (`ocr.py`)

**OCR** means Optical Character Recognition: turning a picture of text into text.

### Step 6: Cut into lines

- **Where:** `find_lines`
- **Why:** TrOCR was made to read **one line**. A whole page gives bad results.
- **How:** it finds the dark ink, removes specks, and smears letters sideways
  so they join into words. Words at a similar height are grouped into a line.
  If two lines touch (a long "y"), the tall box is cut.

### Step 7: Read each line

- **Where:** `load_model`, `recognize_line`
- **Why TrOCR:** it has versions trained on handwriting, it is free, and it
  runs on your computer.
- **How:** TrOCR has two halves:
  - the **encoder** looks at the picture and turns it into numbers that
    describe the shapes;
  - the **decoder** writes the text one **token** (a word or part of a word)
    at a time.
- **Did we train it?** No. We use a **pretrained** model from Microsoft. Using
  a trained model to get answers is called **inference**.
- **Confidence:** for each token the model gives a probability. We take an
  average (the geometric mean). Below 75%, we show a warning.

We send the **gray** image to TrOCR, because black-and-white conversion can
break thin pen strokes.

### Step 8: Clean up the text

- **Where:** `clean_line`, `merge_lines`, `recognize_text`
- **Why:** model output can contain odd symbols and extra spaces.
- **How:** we remove stray symbols, fix spacing, and join a line to the next
  only when it looks like a wrapped sentence.

---

## 6. Part 3: The app and saving

### Step 9: The web app (`app.py`)

- **Why:** so you can use the project without typing code, and fix mistakes.
- **How:** **Streamlit** turns Python into a web page. It runs the whole file
  again after each action, so we keep results in `st.session_state`. A
  **hash** (a fingerprint of the file) tells us whether you uploaded a new image.
- `try / except` catches errors, so the app shows a message instead of crashing.

### Step 10: Saving (`export.py`)

| Format         | Tool              | How                                  |
| -------------- | ----------------- | ------------------------------------ |
| TXT            | `open()`          | Writes the plain text                |
| PDF            | ReportLab         | Places paragraphs on A4 pages        |
| Word           | python-docx       | Adds one paragraph per line          |
| Searchable PDF | ReportLab + pypdf | Picture below, invisible text on top |

---

## 7. Follow one example

1. You upload a photo of your notes.
2. The app sends it to `scan_document`.
3. The gray result goes to `recognize_text`.
4. It finds 4 lines and reads them one by one.
5. The text appears in the box. You change "Rollino" to "Roll No".
6. You press Ctrl+Enter and download. The file contains your corrected text.

## 8. Questions a teacher may ask

**Why blur before finding edges?** To stop noise being detected as edges.

**Why resize and then use the original again?** Small is fast for finding
corners. Full size keeps detail for reading.

**Why is OCR sometimes wrong?** Handwriting differs from person to person, and
the model learned from English text. Names and numbers are hard to guess.

**Does high confidence mean correct?** No. It shows how sure the model is.

**Did you build the AI model?** No. I used pretrained TrOCR and built the
pipeline around it.

**What could be improved?** Better line detection, fine-tuning on our own
handwriting, support for other languages and multi-page PDFs.

## 9. How to learn from this project

1. Run `python test_scanner.py samples\page.jpg` and open the output images.
2. Run `python test_ocr.py samples\page.jpg` and open `output\lines`.
3. Change one setting, run again, and compare.
4. Explain one step aloud in your own words. If you can, you understand it.
