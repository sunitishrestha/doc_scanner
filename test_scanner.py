"""Usage: python test_scanner.py [image_path]"""
import sys
from pathlib import Path

import cv2
import numpy as np

from scanner import enhance, scan_document

ROOT = Path(__file__).parent
SAMPLE = ROOT / "samples" / "sample.jpg"


def make_sample(path):
    """Draw a fake tilted, shadowed page so you can test without a photo."""
    image = np.full((1200, 900, 3), 60, np.uint8)
    page = np.array([[150, 120], [760, 180], [800, 1050], [100, 1000]], np.int32)
    cv2.fillConvexPoly(image, page, (230, 230, 230))
    for i in range(8):
        cv2.putText(image, "Handwritten test line", (200, 300 + i * 80),
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, (40, 40, 40), 2)
    shadow = np.linspace(1.0, 0.5, 900)[None, :, None]  # darker on the right
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), (image * shadow).astype(np.uint8))


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = SAMPLE
        if not path.exists():
            make_sample(path)

    result = scan_document(path)
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "scan.png"), result["scan"])

    if result["found"]:
        cv2.imwrite(str(out / "scan_gray.png"), result["gray"])
        cv2.imwrite(str(out / "scan_color.png"), result["color"])
    else:
        # Photo has no visible page edges: clean the whole image instead
        gray, binary = enhance(result["color"])
        cv2.imwrite(str(out / "scan.png"), binary)
        cv2.imwrite(str(out / "scan_gray.png"), gray)
    print("Document found:", result["found"])
    print("Saved to:", out / "scan.png")


if __name__ == "__main__":
    main()