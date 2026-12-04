import base64
import cv2
import numpy as np

def encode_image_to_base64(image_bgr):
    _, buffer = cv2.imencode(".png", image_bgr)
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def create_fov_mask(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fov_mask = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(fov_mask, [largest], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    return cv2.erode(fov_mask, kernel, iterations=1)

def detect_hemorrhages(image_bytes):
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file.")

    max_dim = 600
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    fov_mask = create_fov_mask(img)
    retinal_area = int(np.count_nonzero(fov_mask))
    if retinal_area == 0:
        fov_mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
        retinal_area = img.shape[0] * img.shape[1]

    green = img[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, bh_kernel)
    blackhat_masked = cv2.bitwise_and(blackhat, blackhat, mask=fov_mask)

    valid_pixels = blackhat_masked[fov_mask > 0]
    thresh_val = max(25, min(90, int(np.mean(valid_pixels) + 2.2 * np.std(valid_pixels)))) if valid_pixels.size else 35
    _, lesion_mask = cv2.threshold(blackhat_masked, thresh_val, 255, cv2.THRESH_BINARY)

    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated, overlay = img.copy(), img.copy()
    detected_lesions, total_lesion_area = [], 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 35 or area > (retinal_area * 0.12):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if max(bw, bh) / float(min(bw, bh) + 1e-5) > 3.2:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if area / float(hull_area + 1e-5) < 0.45:
            continue

        total_lesion_area += area
        detected_lesions.append({"id": len(detected_lesions) + 1, "x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "area_px": round(float(area), 1)})
        cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), -1)
        cv2.rectangle(annotated, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (0, 255, 128), 2)
        cv2.putText(annotated, f"H{len(detected_lesions)}", (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)
    lesion_count = len(detected_lesions)
    affected_pct = round((total_lesion_area / float(retinal_area)) * 100.0, 2)

    if lesion_count == 0:
        severity, risk_level = "Normal (No Hemorrhages Detected)", "low"
    elif lesion_count <= 3 and affected_pct < 0.8:
        severity, risk_level = "Mild Hemorrhage / Microaneurysms", "moderate"
    elif lesion_count <= 8 and affected_pct < 2.5:
        severity, risk_level = "Moderate Retinal Hemorrhage", "high"
    else:
        severity, risk_level = "Severe Hemorrhage Detected", "critical"

    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return {
        "lesion_count": lesion_count,
        "affected_area_pct": affected_pct,
        "severity": severity,
        "risk_level": risk_level,
        "lesions": detected_lesions[:20],
        "original_image": encode_image_to_base64(img),
        "enhanced_image": encode_image_to_base64(enhanced_bgr),
        "annotated_image": encode_image_to_base64(annotated),
    }

def generate_sample_fundus_bytes():
    size = 512
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center, radius = (size // 2, size // 2), 225
    cv2.circle(img, center, radius, (45, 95, 195), -1)
    y_idx, x_idx = np.ogrid[:size, :size]
    dist = np.sqrt((x_idx - center[0]) ** 2 + (y_idx - center[1]) ** 2)
    vignette = np.clip(1.15 - (dist / (radius * 1.15)) ** 2, 0.25, 1.0)
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c] * vignette, 0, 255).astype(np.uint8)
    cv2.circle(img, (175, 255), 34, (130, 215, 250), -1)
    img = cv2.GaussianBlur(img, (15, 15), 0)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    img[mask == 0] = 0
    for pos, axes, angle in [((310, 190), (14, 11), 20), ((355, 275), (18, 13), -15), ((270, 345), (12, 10), 10), ((235, 155), (10, 8), 35), ((380, 210), (9, 9), 0), ((315, 310), (11, 8), -25)]:
        cv2.ellipse(img, pos, axes, angle, 0, 360, (18, 22, 105), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, buffer = cv2.imencode(".png", img)
    return buffer.tobytes()
