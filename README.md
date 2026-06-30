# 🎓 EduPredict AI — Student Performance Prediction & Guidance System

A **100% free, open-source** end-to-end educational intelligence platform combining:
- 📊 **Data Science** — Academic EDA & Analytics
- 🤖 **Machine Learning** — Score & Grade Prediction (Random Forest / Gradient Boosting / XGBoost)
- 🧠 **AI Study Planner** — Rule-based personalized guidance (no paid API needed)

---

## 🚀 Features

| Module | Details |
|---|---|
| Academic Analytics | EDA, subject analysis, attendance impact, correlation heatmaps |
| Student Segmentation | K-Means clustering with radar profiles and elbow curves |
| ML Score Prediction | RF / GBM / XGBoost with feature importance & live prediction |
| AI Study Planner | Weekly schedules, weak topic detection, free resource links |
| At-Risk Detection | Early warning system with intervention recommendations |
| Progress Reports | Semester trends, top/bottom performers, CSV export |

---

## 🛠️ Local Setup

```bash
# 1. Clone or copy project files
cd student_performance_system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud (FREE)

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "EduPredict AI - Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/edupredict-ai.git
   git push -u origin main
   ```

2. **Deploy**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click **New App** → select your repo → `app.py`
   - Click **Deploy** — your public URL will be ready in ~2 minutes!

---

## 📁 Project Structure

```
student_performance_system/
├── app.py                  # Main Streamlit application
├── ml_models.py            # ML training: RF, GBM, XGBoost, K-Means
├── study_planner.py        # Rule-based AI study plan generator
├── data_generator.py       # Synthetic dataset generator (200+ students)
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Dark theme configuration
└── README.md
```

---

## 📋 CSV Upload Format

Your CSV should include columns like:

| Column | Description |
|---|---|
| `Student_ID` | Unique student identifier |
| `Name` | Student name |
| `Department` | Academic department |
| `Semester` | Current semester (1–8) |
| `Attendance_Percentage` | 0–100 |
| `Study_Hours_Per_Day` | Daily study hours |
| `Assignment_Completion_Rate` | 0–100% |
| `Participation_Level` | 1–10 |
| `Previous_GPA` | 0–10 |
| `Project_Score` | 0–100 |
| `Mathematics_Score` | 0–100 |
| `Physics_Score` | 0–100 |
| `Chemistry_Score` | 0–100 |
| `Programming_Score` | 0–100 |
| `English_Score` | 0–100 |
| `Statistics_Score` | 0–100 |
| `Final_Score` | 0–100 |
| `Grade` | A+/A/B/C/D/F |
| `Risk_Level` | High/Medium/Low |

---

## 🆓 100% Free Stack

- **Python** — Language
- **Streamlit** — Web framework
- **Scikit-Learn** — ML models & clustering
- **XGBoost** — Gradient boosting
- **Plotly** — Interactive charts
- **Pandas / NumPy** — Data processing
- **Streamlit Community Cloud** — Free hosting

*No OpenAI API. No Anthropic API. No paid services. Zero cost.*

---

## 📄 License

MIT License — Free to use, modify, and deploy.
