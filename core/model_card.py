"""Verified facts about the trained model — single source of truth.

Every value here is taken from x_ray.ipynb (code + saved outputs) or read
from pneumonia_cnn_model.keras itself. Nothing is estimated or invented.
Used by the "О модели" page, the PDF report and README.md.
"""

# Authors of this project and of the trained model (shown on the "О модели" page).
PROJECT_AUTHORS = ["Yzaat", "Dair", "Kalys", "Ilimbek", "Milana", "Janara"]

DATASET = {
    "name": "Chest X-Ray Images (Pneumonia)",
    "authors": "D. Kermany, K. Zhang, M. Goldbaum (Guangzhou Women and Children's Medical Center)",
    "kaggle": "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
    "mendeley": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
    "doi": "10.17632/rscbjbr9sj.2",
    "paper": "Kermany D.S. et al. Identifying Medical Diagnoses and Treatable Diseases by "
             "Image-Based Deep Learning. Cell, 2018, 172(5):1122–1131. doi:10.1016/j.cell.2018.02.010",
    "license": "CC BY 4.0",
    "population": "педиатрические пациенты (1–5 лет), передне-задняя проекция",
    "train_images": 5216,   # notebook output: "Found 5216 files belonging to 2 classes."
    "test_images": 624,     # notebook output: "Found 624 files belonging to 2 classes."
    "test_normal": 234,     # classification report support
    "test_pneumonia": 390,
}

ARCHITECTURE = [
    # (layer, output shape, parameters) — read from the saved model
    ("Вход", "150 × 150 × 3", 0),
    ("Аугментация (RandomRotation 0.1, RandomZoom 0.1, RandomContrast 0.1) — только при обучении", "150 × 150 × 3", 0),
    ("Rescaling (1/255)", "150 × 150 × 3", 0),
    ("Conv2D 32, 3×3, ReLU", "148 × 148 × 32", 896),
    ("MaxPooling2D 2×2", "74 × 74 × 32", 0),
    ("Conv2D 64, 3×3, ReLU", "72 × 72 × 64", 18_496),
    ("MaxPooling2D 2×2", "36 × 36 × 64", 0),
    ("Conv2D 128, 3×3, ReLU (слой для Grad-CAM)", "34 × 34 × 128", 73_856),
    ("MaxPooling2D 2×2", "17 × 17 × 128", 0),
    ("Flatten", "36 992", 0),
    ("Dense 128, ReLU", "128", 4_735_104),
    ("Dropout 0,5", "128", 0),
    ("Dense 1, sigmoid", "1", 129),
]
TOTAL_PARAMS = 4_828_481

TRAINING = {
    "optimizer": "Adam (параметры по умолчанию)",
    "loss": "binary cross-entropy",
    "batch_size": 32,
    "max_epochs": 20,
    "early_stopping": "EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)",
    "epochs_run": 9,
    "best_epoch": 2,
    "best_val_loss": 0.3417,
}

# Notebook cell 12: sklearn classification_report on the 624-image test split.
METRICS = {
    "accuracy": 0.88,
    "per_class": {
        "NORMAL": {"precision": 0.89, "recall": 0.76, "f1": 0.82, "support": 234},
        "PNEUMONIA": {"precision": 0.87, "recall": 0.94, "f1": 0.90, "support": 390},
    },
    "macro_f1": 0.86,
    "weighted_f1": 0.87,
}

METRICS_CAVEAT = (
    "В ноутбуке обучения тестовая выборка (624 снимка) использовалась одновременно как "
    "validation_data для ранней остановки и выбора лучшей эпохи (restore_best_weights). "
    "Поэтому приведённые метрики не являются полностью независимой оценкой и, вероятно, "
    "несколько завышены. Независимая внешняя валидация не проводилась."
)

LIMITATIONS = [
    "Модель обучена на одном наборе данных: детские рентгенограммы (1–5 лет) одного медицинского центра (Гуанчжоу, Китай). "
    "На снимках взрослых, других аппаратов и учреждений точность может существенно снижаться.",
    "Модель решает только бинарную задачу «норма / пневмония» и не обучалась распознавать другие заболевания "
    "(туберкулёз, опухоли, COVID-19 и т. д.). Снимок с другой патологией может быть отнесён к любому из двух классов.",
    "Модель не проверяет, что изображение действительно является рентгенограммой грудной клетки.",
    "Числовая оценка — выход сигмоиды; калибровка не проводилась. Оценка 92 % не означает вероятность заболевания 92 %.",
    "Метрики получены на тестовой выборке, которая также использовалась для ранней остановки обучения, — они, вероятно, оптимистичны.",
    "Обучающая выборка несбалансирована (пневмония преобладает), что может смещать модель в сторону класса «Пневмония».",
    "Изображение приводится к 150 × 150 пикс. без сохранения пропорций — мелкие детали теряются.",
    "Grad-CAM показывает области, повлиявшие на ответ модели, а не подтверждённую локализацию патологии. "
    "На 100 снимках, не использовавшихся при обучении, медиана доли карты в центральной трети изображения "
    "(средостение, шея) составила 53 % — модель может опираться и на нелёгочные признаки.",
]

DISCLAIMER = (
    "ВАЖНО: Проект является учебной и исследовательской разработкой. Он не проходил клиническую "
    "валидацию и не зарегистрирован в качестве медицинского изделия. Результаты работы модели не "
    "являются медицинским диагнозом, не предназначены для самостоятельного принятия медицинских "
    "решений и не заменяют консультацию квалифицированного врача."
)

SCORE_EXPLANATION = (
    "Оценка модели — это числовой выход нейронной сети (сигмоида), а не клинически проверенная "
    "вероятность заболевания. Калибровка оценок не проводилась, поэтому, например, значение 92 % "
    "не означает, что вероятность пневмонии у пациента равна 92 %."
)

GRADCAM_NOTE = (
    "Выделенные области указывают на участки изображения, повлиявшие на предсказание модели. "
    "Они не являются подтверждёнными локализациями заболевания."
)
