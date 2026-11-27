"""Предобработка изображений и классификация с помощью обученной CNN."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

from data import CLASS_NAMES

MODEL_PATH = Path(__file__).resolve().parent / "fashion_cnn.keras"


@lru_cache(maxsize=1)
def get_model():
    """Загружает модель один раз, а не при каждом запросе к Flask."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Модель не найдена. Сначала выполните команду: python train.py"
        )
    return load_model(MODEL_PATH)


def prepare_image(image):
    """
    Подготавливает фотографию к формату Fashion-MNIST.

    Для фотографий на светлом фоне:
    - определяет границы тёмного предмета;
    - обрезает лишний фон;
    - инвертирует изображение, чтобы предмет был светлым на чёрном фоне.

    Затем сохраняет пропорции, центрирует предмет и меняет размер на 28x28.
    """
    # Учитываем ориентацию фотографии и переводим её в оттенки серого.
    image = ImageOps.exif_transpose(image).convert("L")

    gray = np.asarray(image, dtype=np.uint8)

    # Оцениваем цвет фона по углам изображения.
    h, w = gray.shape
    corner_size = max(1, min(h, w) // 20)
    corners = np.concatenate([
        gray[:corner_size, :corner_size].ravel(),
        gray[:corner_size, -corner_size:].ravel(),
        gray[-corner_size:, :corner_size].ravel(),
        gray[-corner_size:, -corner_size:].ravel(),
    ])
    background_level = float(np.median(corners))

    # Выделяем объект относительно фона.
    if background_level >= 160:
        # Светлый/белый фон: находим пиксели заметно темнее фона.
        threshold = min(245, background_level - 18)
        mask = gray < threshold
        image = ImageOps.invert(image)
    else:
        # Тёмный фон (похожий на Fashion-MNIST): объект обычно светлее.
        mask = gray > max(12, background_level + 18)

    # Обрезаем пустые поля, если удалось обнаружить объект.
    ys, xs = np.where(mask)
    if len(xs) > 0 and len(ys) > 0:
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1

        # Небольшой запас вокруг объекта, чтобы не обрезать края.
        box_w = right - left
        box_h = bottom - top
        margin_x = max(1, int(box_w * 0.08))
        margin_y = max(1, int(box_h * 0.08))

        left = max(0, left - margin_x)
        top = max(0, top - margin_y)
        right = min(w, right + margin_x)
        bottom = min(h, bottom + margin_y)

        image = image.crop((left, top, right, bottom))

    # Вписываем изображение в квадрат, не искажая пропорции.
    image.thumbnail((24, 24), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), color=0)
    offset = ((28 - image.width) // 2, (28 - image.height) // 2)
    canvas.paste(image, offset)

    # Fashion-MNIST использует значения float в диапазоне [0, 1].
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return array[None, ..., None]


def classify_image(image):
    """Возвращает наиболее вероятный класс и вероятности всех классов."""
    model = get_model()
    batch = prepare_image(image)

    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))

    return {
        "class_id": index,
        "class_name": CLASS_NAMES[index],
        "confidence": float(probabilities[index]),
        "probabilities": probabilities.tolist(),
    }
