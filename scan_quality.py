"""Conservative colour fundus intake heuristics, not a clinical gradability model."""
import cv2
import numpy as np
from PIL import Image


def quality_issue(path):
    """Return a retake reason or None. Work at a fixed scale to limit memory."""
    with Image.open(path) as source:
        if min(source.size) < 224:
            return "The scan is too small. Use a colour fundus photograph at least 224 pixels on each side."
        source.thumbnail((512, 512), Image.Resampling.LANCZOS)
        rgb = np.asarray(source.convert("RGB"))
    red, green, blue = cv2.split(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mask = (gray > 15).astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    invalid = "The retinal field is unclear. Upload a colour fundus photograph with the retinal border visible."
    # An ordinary rectangular photo often has foreground reaching its corners.
    dh, dw = max(1, h // 14), max(1, w // 14)
    corners = (gray[:dh, :dw], gray[:dh, -dw:], gray[-dh:, :dw], gray[-dh:, -dw:])
    if sum(np.mean(patch < 25) >= .80 for patch in corners) < 3:
        return invalid
    if not contours:
        return invalid
    field = max(contours, key=cv2.contourArea)
    x, y, fw, fh = cv2.boundingRect(field)
    area = cv2.contourArea(field)
    if (area < .25 * w * h or not .65 < fw / fh < 1.6
            or not .60 < area / (fw * fh) < .96
            or cv2.pointPolygonTest(field, (w / 2, h / 2), False) < 0):
        return invalid
    # Exclude the field boundary so a crisp border cannot mask retinal blur.
    roi = np.zeros_like(mask)
    cv2.drawContours(roi, [field], -1, 1, -1)
    interior = cv2.erode(roi, np.ones((25, 25), np.uint8), borderValue=0).astype(bool)
    if not interior.any():
        return invalid
    r, g, b = (float(channel[interior].mean()) for channel in (red, green, blue))
    if g < 18 or g > 215 or np.mean(gray[interior] > 245) > .15:
        return "The scan is too dark or washed out. Retake it with even lighting."
    if r < 1.08 * g or g < 1.02 * b:
        return invalid
    contrast = np.percentile(green[interior], 95) - np.percentile(green[interior], 5)
    smooth = cv2.GaussianBlur(green.astype(np.float32), (3, 3), .65)
    detail = cv2.Laplacian(smooth, cv2.CV_32F)[interior].var()
    if contrast < 14 or detail < 1.4:
        return "The scan lacks sharp detail or contrast. Refocus and retake the photograph."
    # Look for elongated dark features on the green channel, not lesions.
    dark = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    lines = ((dark >= 9) & interior).astype("uint8")
    parts, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if sum(cv2.arcLength(c, True) > 45 for c in parts) < 3:
        return invalid
    return None
