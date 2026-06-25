import cv2
import os
import sys

_MODELO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "face_detection.onnx"
)
_detector_cache = {}


def _get_detector(ancho, alto, score_threshold=0.7):
    key = (ancho, alto, score_threshold)
    if key not in _detector_cache:
        _detector_cache[key] = cv2.FaceDetectorYN.create(
            _MODELO, "", (ancho, alto), score_threshold=score_threshold
        )
    return _detector_cache[key]


def _detectar(imagen):
    alto, ancho = imagen.shape[:2]
    detector = _get_detector(ancho, alto)
    _, rostros = detector.detect(imagen)

    if rostros is None:
        return []

    return [
        (int(r[0]), int(r[1]), int(r[2]), int(r[3]), float(r[-1]))
        for r in rostros
    ]


def detectar_rostros(ruta_imagen):
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta_imagen}")
    return _detectar(imagen)


def detectar_rostros_frame(frame):
    return _detectar(frame)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python detector.py <ruta_imagen>")
        sys.exit(1)

    rostros = detectar_rostros(sys.argv[1])
    print(f"Rostros detectados: {len(rostros)}")
    for i, (x, y, w, h, confianza) in enumerate(rostros, 1):
        print(f"  Rostro {i}: x={x}, y={y}, w={w}, h={h}, confianza={confianza:.2f}")
