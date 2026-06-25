import sys

import cv2
import numpy as np

from detector import detectar_rostros_frame
from masks import (
    aplicar_bigote,
    aplicar_corona,
    aplicar_difuminado,
    aplicar_gorro,
    aplicar_lentes,
)

ANCHO_VENTANA = 960
ALTO_BOTONES = 80

COLOR_FONDO = (35, 35, 35)
COLOR_BTN = (75, 75, 75)
COLOR_BTN_ACTIVO = (40, 160, 40)
COLOR_BTN_HOVER = (110, 110, 110)
COLOR_BORDE = (200, 200, 200)
COLOR_TEXTO = (240, 240, 240)
COLOR_TEXTO_ACTIVO = (255, 255, 255)
COLOR_INFO = (100, 200, 255)

MASCARAS = [
    ("Difuminar", aplicar_difuminado),
    ("Lentes", aplicar_lentes),
    ("Gorro", aplicar_gorro),
    ("Bigote", aplicar_bigote),
    ("Corona", aplicar_corona),
]

TECLAS_MASCARA = [ord(str(i)) for i in range(1, 6)]


def _dibujar_boton(canvas, x, y, w, h, texto, activo, hover):
    color = COLOR_BTN_ACTIVO if activo else (COLOR_BTN_HOVER if hover else COLOR_BTN)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), COLOR_BORDE, 2)
    color_texto = COLOR_TEXTO_ACTIVO if activo else COLOR_TEXTO
    escala = 0.55
    grosor = 2 if activo else 1
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    tx = x + (w - tw) // 2
    ty = y + (h + th) // 2
    cv2.putText(canvas, texto, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, escala, color_texto, grosor)


class FaceFilterApp:
    def __init__(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            raise RuntimeError("No se pudo abrir la camara")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._modo_actual = -1
        self._hover_btn = -1
        self._btn_rects = []
        self._running = True
        self._nombre_ventana = (
            "Face Filter  |  [1-5] seleccionar mascara  "
            "|  [0 / click repetido] desactivar  |  [q] salir"
        )

        cv2.namedWindow(self._nombre_ventana)
        cv2.setMouseCallback(self._nombre_ventana, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self._hover_btn = self._hit_test_btn(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            idx = self._hit_test_btn(x, y)
            if idx >= 0:
                self._modo_actual = idx if self._modo_actual != idx else -1

    def _hit_test_btn(self, x, y):
        for i, (bx, by, bw, bh) in enumerate(self._btn_rects):
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return i
        return -1

    def _dibujar_interfaz(self, canvas, y_start):
        n = len(MASCARAS)
        margen = 20
        gap = 15
        btn_w = (ANCHO_VENTANA - 2 * margen - (n - 1) * gap) // n
        btn_h = 50
        btn_y = y_start + (ALTO_BOTONES - btn_h) // 2

        self._btn_rects = []
        for i, (nombre, _) in enumerate(MASCARAS):
            btn_x = margen + i * (btn_w + gap)
            activo = i == self._modo_actual
            hover = i == self._hover_btn
            _dibujar_boton(canvas, btn_x, btn_y, btn_w, btn_h, nombre, activo, hover)
            self._btn_rects.append((btn_x, btn_y, btn_w, btn_h))

        if self._modo_actual >= 0:
            txt = f"Modo activo: {MASCARAS[self._modo_actual][0]}"
        else:
            txt = "Sin filtro - Haz clic en un boton o presiona [1-5]"
        cv2.putText(
            canvas,
            txt,
            (20, y_start + ALTO_BOTONES - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            COLOR_INFO,
            1,
        )

    def run(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            escala = (ANCHO_VENTANA - 40) / w
            nuevo_w = int(w * escala)
            nuevo_h = int(h * escala)
            frame_resized = cv2.resize(frame, (nuevo_w, nuevo_h))

            if self._modo_actual >= 0:
                rostros = detectar_rostros_frame(frame)
                if rostros:
                    sx = nuevo_w / w
                    sy = nuevo_h / h
                    for rx, ry, rw, rh, conf in rostros:
                        rostro_escalado = (
                            int(rx * sx),
                            int(ry * sy),
                            int(rw * sx),
                            int(rh * sy),
                            conf,
                        )
                        mascara_fn = MASCARAS[self._modo_actual][1]
                        frame_resized = mascara_fn(frame_resized, rostro_escalado)

            canvas = np.full(
                (nuevo_h + ALTO_BOTONES, ANCHO_VENTANA, 3), COLOR_FONDO, dtype=np.uint8
            )
            x_offset = (ANCHO_VENTANA - nuevo_w) // 2
            canvas[:nuevo_h, x_offset : x_offset + nuevo_w] = frame_resized

            cv2.rectangle(
                canvas,
                (0, nuevo_h),
                (ANCHO_VENTANA - 1, nuevo_h),
                COLOR_BORDE,
                1,
            )

            self._dibujar_interfaz(canvas, nuevo_h)

            cv2.imshow(self._nombre_ventana, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("0"):
                self._modo_actual = -1
            elif key in TECLAS_MASCARA:
                idx = TECLAS_MASCARA.index(key)
                self._modo_actual = idx if self._modo_actual != idx else -1

        self._cap.release()
        cv2.destroyAllWindows()


def main():
    try:
        app = FaceFilterApp()
        app.run()
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
