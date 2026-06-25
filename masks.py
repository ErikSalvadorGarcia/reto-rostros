import cv2
import numpy as np


def _blur_roi(frame, x, y, w, h):
    hf, wf = frame.shape[:2]
    x, y = max(0, x), max(0, y)
    w = min(w, wf - x)
    h = min(h, hf - y)
    if w < 2 or h < 2:
        return frame
    ksize = max(3, (min(w, h) // 10) * 2 + 1)
    roi = frame[y : y + h, x : x + w]
    roi = cv2.GaussianBlur(roi, (ksize, ksize), ksize // 2)
    frame[y : y + h, x : x + w] = roi
    return frame


def aplicar_difuminado(frame, rostro):
    x, y, w, h, _ = rostro
    return _blur_roi(frame, x, y, w, h)


def aplicar_lentes(frame, rostro):
    x, y, w, h, _ = rostro
    eye_y = y + int(h * 0.30)
    eye_h = max(1, int(h * 0.18))
    lens_w = max(1, int(w * 0.30))
    bridge_w = max(1, int(w * 0.08))

    lx1 = x + int(w * 0.10)
    lx2 = lx1 + lens_w
    rx2 = x + w - int(w * 0.10)
    rx1 = rx2 - lens_w

    cv2.rectangle(frame, (lx1, eye_y), (lx2, eye_y + eye_h), (15, 15, 15), -1)
    cv2.rectangle(frame, (rx1, eye_y), (rx2, eye_y + eye_h), (15, 15, 15), -1)

    cv2.rectangle(
        frame,
        (lx2, eye_y + int(eye_h * 0.3)),
        (rx1, eye_y + int(eye_h * 0.7)),
        (15, 15, 15),
        -1,
    )

    glare_h = max(1, eye_h // 3)
    cv2.rectangle(
        frame,
        (lx1 + 4, eye_y + 3),
        (lx1 + lens_w // 3, eye_y + glare_h),
        (160, 160, 160),
        -1,
    )
    cv2.rectangle(
        frame,
        (rx1 + 4, eye_y + 3),
        (rx1 + lens_w // 3, eye_y + glare_h),
        (160, 160, 160),
        -1,
    )

    arm_y1 = eye_y + eye_h // 2
    cv2.line(frame, (lx1, arm_y1), (x - int(w * 0.05), eye_y + int(eye_h * 0.2)), (30, 30, 30), 3)
    cv2.line(frame, (rx2, arm_y1), (x + w + int(w * 0.05), eye_y + int(eye_h * 0.2)), (30, 30, 30), 3)

    return frame


def aplicar_gorro(frame, rostro):
    x, y, w, h, _ = rostro
    top_y = y - int(h * 0.45)
    bottom_y = y + int(h * 0.05)

    pts = np.array(
        [
            [x - int(w * 0.12), bottom_y],
            [x + w + int(w * 0.12), bottom_y],
            [x + w // 2, top_y],
        ],
        np.int32,
    )
    cv2.fillPoly(frame, [pts], (40, 40, 200))

    trim_h = max(1, int(h * 0.04))
    cv2.rectangle(
        frame,
        (x - int(w * 0.12), bottom_y - trim_h),
        (x + w + int(w * 0.12), bottom_y),
        (240, 240, 240),
        -1,
    )

    pompom_r = max(2, int(w * 0.07))
    cv2.circle(frame, (x + w // 2, top_y), pompom_r, (240, 240, 240), -1)

    return frame


def aplicar_bigote(frame, rostro):
    x, y, w, h, _ = rostro
    cx = x + w // 2
    my = y + int(h * 0.58)
    thickness = max(2, int(h * 0.03))

    cv2.ellipse(
        frame,
        (cx - int(w * 0.15), my),
        (int(w * 0.20), thickness),
        0, 190, 350,
        (25, 25, 25),
        -1,
    )
    cv2.ellipse(
        frame,
        (cx + int(w * 0.15), my),
        (int(w * 0.20), thickness),
        0, 190, 350,
        (25, 25, 25),
        -1,
    )

    return frame


def aplicar_corona(frame, rostro):
    x, y, w, h, _ = rostro
    top_y = y - int(h * 0.30)
    bottom_y = y + int(h * 0.05)
    gold = (0, 215, 255)
    num_spikes = 5

    spike_w = w // (num_spikes * 2)

    pts = [(x - int(w * 0.06), bottom_y)]
    for i in range(num_spikes):
        bx = x + int((i + 1) * w / (num_spikes + 1))
        pts.append((bx - spike_w, bottom_y))
        pts.append((bx, top_y + (int(h * 0.06) if i % 2 == 0 else 0)))
        pts.append((bx + spike_w, bottom_y))
    pts.append((x + w + int(w * 0.06), bottom_y))

    cv2.fillPoly(frame, [np.array(pts, np.int32)], gold)

    band_h = max(2, int(h * 0.04))
    cv2.rectangle(
        frame,
        (x - int(w * 0.06), bottom_y - band_h),
        (x + w + int(w * 0.06), bottom_y),
        gold,
        -1,
    )

    gem_colors = [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 180, 0)]
    gem_r = max(2, int(w * 0.025))
    for i, color in enumerate(gem_colors):
        gx = x + int((i + 1) * w / 6)
        gy = bottom_y - band_h // 2
        cv2.circle(frame, (gx, gy), gem_r, color, -1)

    return frame
