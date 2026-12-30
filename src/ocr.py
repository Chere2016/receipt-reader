"""Clean a receipt photo with OpenCV, then read it with Tesseract OCR, keeping the layout.

The clean-up steps, each optional so the evaluation can measure what it adds:
  gray       colour -> grey (OCR only needs brightness)
  crop       find the receipt (the largest bright shape) and cut away the table around it
  deskew     measure the angle of the text lines and rotate them level
  upscale    enlarge so letters are about 30 pixels tall, the size Tesseract reads best
  threshold  adaptive black/white: each pixel compared with its neighbourhood, so shadows don't turn black

Layout: Tesseract returns every word with its box and line number. We rebuild each line left to right
and put wide gaps back as spaces, so "EGG TART ........ 13,000" keeps the name and the price on one line
with the price on the right. That is what lets a text model tell which price belongs to which item.
"""

import cv2
import numpy as np
import pytesseract

STEPS = ["gray", "crop", "deskew", "upscale", "threshold"]  # every step, in the order they run
# chosen on the validation receipts by src/ocr_check.py: deskew, upscale and threshold made names easier
# to read but broke thin digits, so fewer prices were read right; the photos are mostly level already
DEFAULT_STEPS = ["gray", "crop"]
PSM = 6  # Tesseract page mode: 6 = one block of text (chosen by src/ocr_check.py on validation)


def crop(gray):
    """Cut out the largest bright region (the receipt paper). Unchanged if none is clearly found."""
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # paper vs background
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < 0.2 * gray.shape[0] * gray.shape[1]:  # too small to be the receipt: keep the whole photo
        return gray
    return gray[y : y + h, x : x + w]


def skew_angle(gray):
    """Angle of the text lines in degrees, from long near-horizontal edges (Hough lines). 0 if unsure."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, threshold=100, minLineLength=gray.shape[1] // 4, maxLineGap=20
    )
    if lines is None:
        return 0.0
    angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1)) for x1, y1, x2, y2 in lines.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) < 15]  # only lines that are almost level: text lines, rules
    return float(np.median(angles)) if angles else 0.0


def rotate(gray, angle):
    """Rotate around the centre; the corners that come in are filled white like the paper."""
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def preprocess(image, steps=DEFAULT_STEPS):
    """Apply the chosen steps, in the fixed order of STEPS. image: BGR array from cv2.imread."""
    if not steps:
        return image  # the raw photo (Tesseract makes it grey itself)
    out = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # every other step works on grey
    if "crop" in steps:
        out = crop(out)
    if "deskew" in steps:
        angle = skew_angle(out)
        if 0.3 < abs(angle):  # tiny angles: rotating would only blur the letters
            out = rotate(out, angle)
    if "upscale" in steps and out.shape[1] < 1600:
        scale = 1600 / out.shape[1]  # a receipt is ~40 characters wide: 1600 px gives ~30 px letters
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if "threshold" in steps:
        out = cv2.adaptiveThreshold(out, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    return out


def words(image, psm=PSM):
    """Every word Tesseract finds: text, box and which line it is on. --oem 1 = the LSTM engine."""
    config = f"--oem 1 --psm {psm}"
    data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    found = []
    for k, text in enumerate(data["text"]):
        if text.strip():  # rows for blocks, paragraphs and lines have no text
            line = (data["block_num"][k], data["par_num"][k], data["line_num"][k])
            box = (data["left"][k], data["top"][k], data["width"][k], data["height"][k])
            found.append({"text": text, "line": line, "box": box, "conf": float(data["conf"][k])})
    return found


def layout_text(found, width):
    """Rebuild the lines: words left to right, with spaces for gaps, on a grid ~60 characters wide."""
    lines = {}
    for w in found:
        lines.setdefault(w["line"], []).append(w)
    rows = []
    for line in sorted(lines.values(), key=lambda ws: min(w["box"][1] for w in ws)):  # top to bottom
        row = ""
        for w in sorted(line, key=lambda w: w["box"][0]):
            column = int(w["box"][0] / width * 60)  # where the word starts, in characters
            row += " " * max(1, column - len(row)) if row else " " * column
            row += w["text"]
        rows.append(row.rstrip())
    return "\n".join(rows)


def read(path, steps=DEFAULT_STEPS, psm=PSM):
    """Image file -> (text with layout, words with boxes, cleaned image)."""
    image = cv2.imread(str(path))
    clean = preprocess(image, steps)
    found = words(clean, psm)
    return layout_text(found, clean.shape[1]), found, clean
