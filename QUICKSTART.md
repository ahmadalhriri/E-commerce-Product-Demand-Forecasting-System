# Quick Start Guide | دليل البدء السريع

## خطوات سريعة | Quick Steps

### 1. التثبيت | Installation
```bash
pip install -r requirements.txt
```

### 2. تشغيل التحليل الاستكشافي | Run EDA
```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

### 3. تدريب النموذج | Train Model
```bash
python src/train.py
```

### 4. إجراء التنبؤات | Make Predictions
```bash
python src/predict.py
```

## ملاحظات مهمة | Important Notes

- تأكد من وجود البيانات في مجلد `data_set/`
- Make sure data files are in `data_set/` folder
- النماذج المدربة ستُحفظ في مجلد `models/`
- Trained models will be saved in `models/` folder

## هيكل المشروع | Project Structure

```
/
├── README.md                      # توثيق شامل | Full documentation
├── QUICKSTART.md                  # هذا الملف | This file
├── requirements.txt               # المتطلبات | Requirements
├── notebooks/
│   └── exploratory_analysis.ipynb # EDA | التحليل الاستكشافي
├── src/
│   ├── data_preprocessing.py      # معالجة البيانات
│   ├── feature_engineering.py     # هندسة الميزات
│   ├── train.py                   # التدريب
│   └── predict.py                 # التنبؤ
└── models/                        # النماذج (يُُنشأ تلقائياً)
```

For detailed information, see [README.md](README.md)

