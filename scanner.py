"""Document scanning: find the page, flatten it, clean it."""
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path):
    """Load as BGR, respecting the phone's EXIF rotation."""
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def resize_image(image, height=800):
    """Shrink for detection. Returns (small_image, scale)."""
    scale = min(1.0, height / image.shape[0])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray_blur(image):
    """Grayscale, then blur to reduce noise."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def detect_edges(blurred):
    """Canny edges, with small gaps closed."""
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def find_document_contour(edges, min_area_ratio=0.2):
    """Largest convex 4-point contour, or None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * edges.shape[0] * edges.shape[1]

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if (len(approx) == 4 and cv2.isContourConvex(approx)
                and cv2.contourArea(approx) >= min_area):
            return approx.reshape(4, 2).astype("float32")
    return None


def find_page(small):
    """Try edges first, then look for a large bright area (the paper)."""
    blurred = to_gray_blur(small)
    corners = find_document_contour(detect_edges(blurred))
    if corners is not None:
        return corners

    # Backup: split the photo into bright (paper) and dark (table)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # The hull ignores small dents, such as a finger or a torn edge
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    ratio = cv2.contourArea(hull) / (mask.shape[0] * mask.shape[1])
    if not 0.2 <= ratio <= 0.98:
        return None

    perimeter = cv2.arcLength(hull, True)
    for tolerance in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, tolerance * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype("float32")
    return None


def order_corners(points):
    """Order as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype="float32")
    center = points.mean(axis=0)
    # Sorting by angle gives clockwise order on screen
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    # Start from the corner nearest the image's top-left
    return np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)


def four_point_transform(image, corners):
    """Warp the page into a flat, top-down rectangle."""
    tl, tr, br, bl = order_corners(corners)
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))

    src = np.array([tl, tr, br, bl], dtype="float32")
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                    [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def remove_shadows(gray):
    """Estimate the paper background and divide it out."""
    background = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    background = cv2.medianBlur(background, 21)
    return cv2.divide(gray, background, scale=255)


def enhance(image):
    """Returns (enhanced_gray, black_and_white)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = remove_shadows(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(flat)
    binary = cv2.adaptiveThreshold(
        cv2.GaussianBlur(contrast, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 40)
    return contrast, binary


def scan_document(path):
    """Full pipeline. Falls back to the original image if no page is found."""
    original = load_image(path)
    small, scale = resize_image(original)
    corners = find_page(small)

    if corners is None:
        warnings.warn("No document found. Returning the original image.")
        return {"found": False, "scan": original, "gray": None,
                "color": original, "corners": None}

    # Map corners back so we warp the full-resolution photo
    corners = order_corners(corners / scale)
    color = four_point_transform(original, corners)
    color = color[8:-8, 8:-8]  # trim the dark rim left at the page edge
    gray, binary = enhance(color)
    return {"found": True, "scan": binary, "gray": gray,
            "color": color, "corners": corners}