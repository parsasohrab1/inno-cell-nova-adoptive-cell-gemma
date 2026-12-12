# CellNova Adaptive

نان‌بورد تحقیقاتی برای قابل‌اعتماد کردن پیش‌بینی پاسخ دارویی وقتی مدل از آزمایشگاه مبدأ به آزمایشگاه مقصد می‌رود. خروجی، تحلیل پژوهشی است و توصیهٔ درمانی نیست.

روش محاسباتی پیاده‌شده **CAMLC** است: تفکیک رانش فنی و زیستی، کالیبراسیون مقصد، بازهٔ عدم‌قطعیت، و درگاه پذیرش. این پنج بخش یک ترتیب اجرا، سه تابع هدف بلوکی و چند قید سخت برای انتشار دارند.

## اجرای شواهد

```powershell
$env:PYTHONPATH = "src"
python -m unittest tests.test_camlc
python scripts/run_trl5_benchmark.py
```

خروجی‌ها:

- `results/trl5_report.json` — اعداد پنج دانه
- `dashboard/index.html` — داشبورد پژوهشی

وابستگی‌ها در `requirements.txt`: NumPy، SciPy، scikit-learn.

## بلوغ این نسخه

هر ده معیار ثبت‌شده در `src/cellnova/protocol.py` روی میانگین پنج دانه پاس شده است. معنایش اعتبارسنجی نان‌بورد یکپارچه در یک محیط مرتبطِ شبیه‌سازی‌شده است: آزمایشگاه، پلتفرم، پروتکل، بچ، آفست سنجش، تغییر واقعی مقاومت، و برنامهٔ زیستی خارج از زیرفضای مبدأ.

دادهٔ بیمار یا ارگانوئید بایگانی‌شده در این نسخه نیست. جزئیات و مرز ادعا در `docs/TRL5-EVIDENCE.md`.

## سندها

- `docs/BRS-CellNova-Adaptive.md` — نیاز کسب‌وکار
- `docs/SRS-CellNova-Adaptive.md` — نیاز نرم‌افزار
- `docs/ALGORITHM-AND-CLAIMS.md` — الگوریتم و پیش‌نویس Claims
- `docs/EVALUATION_PROTOCOL.md` — پروتکل ارزیابی
- `docs/TRL5-EVIDENCE.md` — نتیجهٔ اجرا
