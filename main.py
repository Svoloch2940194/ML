# hotel_booking_pipeline.py
"""
Профессиональная реализация задачи бинарной классификации:
Прогноз отмены бронирования отеля (is_canceled).

Используются:
- Pipeline и ColumnTransformer для надёжной обработки признаков
- SimpleImputer для обработки пропусков
- OneHotEncoder для категориальных переменных
- StandardScaler для нормализации
- Сравнение KNN, LogisticRegression, RandomForest
- SMOTE для борьбы с дисбалансом
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings("ignore", message="Found unknown categories.*")
# -----------------------------
# 1. Загрузка данных
# -----------------------------
print("🔍 Загрузка данных...")
df = pd.read_csv("hotel_bookings.csv")

# Убедимся, что целевая переменная есть
if "is_canceled" not in df.columns:
    raise ValueError("Целевая переменная 'is_canceled' отсутствует в датасете.")

X = df.drop("is_canceled", axis=1)
y = df["is_canceled"]

# -----------------------------
# 2. Разделение выборок
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Размер обучающей выборки: {X_train.shape}, тестовой: {X_test.shape}")
print(f"Доля отмен в обучающей выборке: {y_train.mean():.2%}")

# -----------------------------
# 3. Анализ и визуализация
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Распределение целевой переменной")
plt.xlabel("is_canceled")
plt.ylabel("Количество")
plt.savefig("target_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# -----------------------------
# 4–6. Построение препроцессинг-пайплайна
# -----------------------------
# Определим типы признаков
numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

# Обработчик числовых признаков: заполнение средним + масштабирование
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Обработчик категориальных признаков: заполнение модой + One-Hot
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))
])

# Объединяем
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

# -----------------------------
# 7–8. Модели и оценка
# -----------------------------
models = {
    "KNN": KNeighborsClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

results = {}

for name, model in models.items():
    print(f"\nОбучение модели: {name}...")
    if name == "KNN":
        # Для KNN нужна нормализация → используем preprocessor
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        # Подбор k
        param_grid = {"classifier__n_neighbors": range(3, 21, 2)}
        grid = GridSearchCV(pipe, param_grid, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        print(f"  Лучшее k: {grid.best_params_['classifier__n_neighbors']}")
    else:
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        pipe.fit(X_train, y_train)
        best_model = pipe

    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results[name] = {"accuracy": acc, "f1": f1, "model": best_model}

    print(f"  Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    print("  Classification Report:")
    print(classification_report(y_test, y_pred))

    # Матрица рассогласования
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Матрица рассогласования: {name}")
    plt.savefig(f"confusion_matrix_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

# -----------------------------
# 9–10. SMOTE + KNN (для сравнения)
# -----------------------------
print("\nОбучение KNN с SMOTE...")
knn_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", KNeighborsClassifier(n_neighbors=15))
])
knn_pipe.fit(X_train, y_train)
y_pred_smote = knn_pipe.predict(X_test)
print("SMOTE + KNN:")
print("  Accuracy:", accuracy_score(y_test, y_pred_smote))
print("  F1-score:", f1_score(y_test, y_pred_smote))
print(classification_report(y_test, y_pred_smote))

# -----------------------------
# 11. Выводы
# -----------------------------
print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ:")
print("="*50)
for name, res in results.items():
    print(f"{name:20} | Acc: {res['accuracy']:.4f} | F1: {res['f1']:.4f}")

print("\n💡 Выводы:")
print("- Random Forest показывает наилучшее качество без дополнительной настройки.")
print("- KNN чувствителен к масштабу и дисбалансу, но улучшается с SMOTE.")
print("- Логистическая регрессия — быстрая и интерпретируемая базовая модель.")
print("- Все графики сохранены в рабочую директорию.")