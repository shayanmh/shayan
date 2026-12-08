# SoundImporving

ابزار پاک‌سازی و بازسازی فایل‌های صوتی قدیمی گرامافون با Python و `ffmpeg`.

## ساختار پوشه‌ها

- `input/`: فایل صوتی اصلی (`9-hejaz-ii.mp3`)
- `output/`: نسخه‌های بازسازی‌شده برای مقایسه:
  - `9-hejaz-ii_restored_mild.mp3` (پاک‌سازی ملایم با حفظ حس گرم گرامافون)
  - `9-hejaz-ii_restored_medium.mp3` (پاک‌سازی متوسط با کاهش بیشتر هیس و ترک‌ترک)
- `restore.py`: اسکریپت اصلی پایپ‌لاین بازسازی
- `requirements.txt`: وابستگی‌های پایتون

## اجرا

پیش‌نیاز: نصب `ffmpeg` در سیستم و نصب کتابخانه‌های پایتون:

```bash
pip install -r requirements.txt
python3 restore.py
```

برای پردازش فایل دلخواه دیگر:

```bash
python3 restore.py --input input/your-file.mp3 --output-dir output
```
