# Fashion-MNIST CNN

## Состав проекта
- `data.py` — загрузка Fashion-MNIST и подготовка тензоров.
- `model.py` — архитектура сверточной нейронной сети.
- `train.py` — обучение, тестирование, графики и сохранение модели.
- `predict.py` — обработка изображения и получение предсказания.
- `app.py` — веб-интерфейс Flask.
- `report.ipynb` — отчет о выполненной работе и просмотр результатов.

## Запуск в Linux
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python app.py
```
После обучения откройте http://127.0.0.1:5000

Модель `fashion_cnn.keras`, метрики `metrics.json` и график `training_history.png`
создаются командой `python train.py`. Первый запуск может скачать Fashion-MNIST.
