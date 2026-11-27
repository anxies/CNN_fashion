"""Веб-интерфейс Flask для классификации изображений одежды."""
from flask import Flask, request, render_template_string
from PIL import Image, UnidentifiedImageError
from predict import classify_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

PAGE = """
<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fashion-MNIST — классификация одежды</title>
<style>
body{font-family:Arial,sans-serif;max-width:720px;margin:50px auto;padding:0 18px;color:#222}
main{border:1px solid #ddd;border-radius:12px;padding:25px}
button{padding:10px 18px;cursor:pointer} .result{margin-top:22px;padding:15px;background:#f2f5f8;border-radius:8px}
.error{color:#b00020} small{color:#666}
</style></head>
<body><main>
<h1>Классификация одежды</h1>
<p>Загрузите изображение предмета одежды. Модель определит один из 10 классов Fashion-MNIST.</p>
<form method="post" enctype="multipart/form-data">
<input type="file" name="image" accept="image/png,image/jpeg,image/webp" required>
<button type="submit">Распознать</button>
</form>
{% if error %}<p class="error">{{ error }}</p>{% endif %}
{% if result %}<section class="result">
<h2>Результат: {{ result.class_name }}</h2>
<p>Уверенность модели: {{ "%.2f"|format(result.confidence * 100) }}%</p>
</section>{% endif %}
<p><small>Для корректной работы используйте изображение, на котором хорошо виден один предмет.</small></p>
</main></body></html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    if request.method == "POST":
        uploaded = request.files.get("image")
        if not uploaded or not uploaded.filename:
            error = "Выберите изображение."
        else:
            try:
                with Image.open(uploaded.stream) as image:
                    result = classify_image(image.copy())
            except (UnidentifiedImageError, OSError):
                error = "Не удалось прочитать файл как изображение."
            except FileNotFoundError as exc:
                error = str(exc)
    return render_template_string(PAGE, result=result, error=error)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
