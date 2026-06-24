# Anti-Phishing URL Detector (Login + Real-time Scan)

This project turns your phishing-analysis notebook into a runnable web app:

- Login-protected dashboard
- Real-time URL phishing detection
- Probability, risk level, and triggered URL signals

## 1) Install

```bash
pip install -r requirements.txt
```

## 2) Run

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Default account:

- Username: `admin`
- Password: `admin123`

Optional environment variables:

- `APP_SECRET_KEY`
- `APP_USERNAME`
- `APP_PASSWORD`

## 3) How real-time detection works

- Frontend sends debounced requests to `POST /api/predict`.
- Backend extracts URL-level features and predicts with `RandomForest`.
- First startup trains model from `phishing_dataset.csv` and caches:
  - `phishing_rf_model.joblib`
  - `phishing_rf_meta.joblib`

## Notes

- This is a defensive anti-phishing detector.
- Some original dataset features need crawling / WHOIS / DNS / external intel.
  For speed and offline support, those are approximated with data-driven defaults.

