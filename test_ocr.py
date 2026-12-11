"""Usage: python test_ocr.py [image_path]"""
import sys
from pathlib import Path

import cv2

from ocr import find_lines, recognize_text
from scanner import enhance, scan_document

ROOT = Path(__file__).parent


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "samples" / "page.jpg"
    result = scan_document(path)

    # TrOCR does better with gray than with harsh black and white
    gray = result["gray"]
    if gray is None:  # no page edges: clean the whole image
        gray, _ = enhance(result["color"])

    # Save the line images so you can see what the model reads
    folder = ROOT / "output" / "lines"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    for number, (crop, _) in enumerate(find_lines(gray), start=1):
        cv2.imwrite(str(folder / f"line_{number:02d}.png"), crop)

    ocr = recognize_text(gray)
    (ROOT / "output" / "text.txt").write_text(ocr["text"], encoding="utf-8")

    print("----- TEXT -----")
    print(ocr["text"])
    print("----------------")
    print(f"Confidence: {ocr['confidence']:.0%}")
    for warning in ocr["warnings"]:
        print("WARNING:", warning)


if __name__ == "__main__":
    main()