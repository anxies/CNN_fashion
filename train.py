"""Обучение CNN на Fashion-MNIST и сохранение результатов."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from data import load_data
from model import build_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fashion_cnn.keras"
METRICS_PATH = BASE_DIR / "metrics.json"
PLOT_PATH = BASE_DIR / "training_history.png"

def main():
    print("TensorFlow:", tf.__version__)
    (x_train, y_train), (x_test, y_test), _ = load_data()

    model = build_model()
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    history = model.fit(
        x_train, y_train,
        batch_size=32,
        epochs=10,
        validation_split=0.2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )],
        verbose=1
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    model.save(MODEL_PATH)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_completed": len(history.history["loss"]),
        "history": {k: [float(v) for v in values]
                    for k, values in history.history.items()}
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="Обучение")
    axes[0].plot(history.history["val_accuracy"], label="Валидация")
    axes[0].set_title("Точность")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Обучение")
    axes[1].plot(history.history["val_loss"], label="Валидация")
    axes[1].set_title("Функция потерь")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.show()

    print(f"Тестовая accuracy: {test_accuracy:.2%}")
    print(f"Тестовая loss: {test_loss:.4f}")
    print("Модель сохранена:", MODEL_PATH)

if __name__ == "__main__":
    main()
