# Breast Cancer Classification

مشروع تدريبي عملته عشان أتعلم أبني ML pipeline منظم من الأول للآخر، على داتا Breast Cancer Wisconsin لتصنيف الحالات Malignant أو Benign.

## اللي عملته

- تحميل الداتا وفحص جودتها (missing values وduplicates).
- Preprocessing وترميز الـ target.
- اختيار أهم 15 خاصية مرتبطة بالـ target.
- Scaling للخصائص وحفظ الـ scaler.
- تدريب 5 موديلات ومقارنتها: Logistic Regression وKNN وDecision Tree وRandom Forest وSVM.
- تسجيل النتائج في MLflow (اختياري، بيتلغي من `config.yaml`).

## التشغيل

```bash
pip install -r requirements.txt
python main.py
```

## ملحوظة

ده مشروع تعليمي على داتا جاهزة، مش أداة طبية. الهدف منه كان أتعلم تنظيم المشروع وتجربة أكتر من موديل ومقارنتهم بنفس الطريقة.
