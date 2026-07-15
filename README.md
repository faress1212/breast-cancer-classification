# Breast Cancer Classification

مشروع Machine Learning كامل لتصنيف حالات سرطان الثدي (Malignant / Benign)
باستخدام Breast Cancer Wisconsin dataset، ببنية منظمة قابلة للتوسع.

## Structure

```
breast-cancer-classification/
├── config/
│   └── config.yaml          # كل الإعدادات: paths, hyperparameters, model settings
├── data/
│   ├── raw/                 # نسخة خام من الداتا (تتولد أوتوماتيك)
│   ├── processed/           # بعد التنظيف والترميز
│   └── README.md
├── notebooks/
│   └── breast_cancer_classification.ipynb   # نوتبوك تفسيري (EDA + تدريب)
├── src/
│   ├── data/                 # load_data.py, preprocessing.py
│   ├── features/              # feature_selection.py
│   ├── models/                 # train_models.py, evaluate.py, save_load.py
│   ├── visualization/            # eda.py
│   ├── pipeline/                  # pipeline.py — يجمع كل الخطوات
│   └── utils/                      # config_loader.py, logger.py
├── models/                  # الموديلات المحفوظة (.pkl)
├── mlruns/                  # MLflow tracking
├── reports/figures/         # الرسومات المحفوظة
├── main.py
├── Makefile
├── requirements.txt
└── .gitignore
```

## Setup

```bash
make install
# أو
pip install -r requirements.txt
```

## Run

```bash
make run
# أو
python main.py
```

هيعمل تلقائيًا:
1. تحميل الداتا وحفظ نسخة خام في `data/raw/`
2. فحص جودة الداتا (missing values, duplicates)
3. Preprocessing (target encoding + diagnosis column) وحفظ النسخة المعالجة في `data/processed/`
4. اختيار أهم 15 خاصية مرتبطة بالـ target
5. Scaling للخصائص وحفظ الـ scaler
6. تدريب 5 موديلات (Logistic Regression, KNN, Decision Tree, Random Forest, SVM) ومقارنة الدقة
7. تسجيل النتائج في MLflow (اختياري، قابل للتعطيل من config.yaml)
8. تقرير تفصيلي (confusion matrix + precision/recall/f1) لأفضل موديل
9. حفظ أفضل موديل في `models/best_model.pkl`

## Notebook

للاستكشاف التفاعلي (EDA + كل خطوات الـ pipeline):

```bash
make notebook
```

## MLflow UI

لمتابعة تجارب التدريب:

```bash
make mlflow-ui
```

## Configuration

كل الإعدادات (test size, top_n features, hyperparameters, تفعيل/تعطيل MLflow...)
موجودة في `config/config.yaml` — عدّل من هناك بدل تعديل الكود.

## Dataset

Breast Cancer Wisconsin (Diagnostic) — متاحة مباشرة عبر `scikit-learn`
(`sklearn.datasets.load_breast_cancer`)، بدون الحاجة لتحميل خارجي.
