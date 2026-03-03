# 🤖 Add-On Lift Studio — CSAO Recommendation System (Zomathon 2026)

An intelligent, context-aware Cart Super Add-On (CSAO) recommendation engine designed to optimize cart value, attach rate, and customer experience in real-time food delivery environments.

Built as part of **Zomathon 2026 – Problem Statement 2**.

---

## 🚀 Project Overview

Add-On Lift Studio is a production-oriented prototype of a real-time recommendation system that suggests relevant add-on items based on:

- 🛒 Current cart composition
- 👤 User behavior & preferences
- 🕒 Temporal context (meal time)
- 📍 Operational context
- 💰 Business optimization signals

The system dynamically updates recommendations as items are added to the cart and balances:

- Conversion probability
- Profit margin
- Affordability
- Diversity
- Latency constraints

---

## 🎯 Objectives

This project aims to:

- Increase Average Order Value (AOV)
- Improve CSAO rail attach rate
- Improve Cart-to-Order (C2O) ratio
- Maintain high acceptance rate
- Serve recommendations within <200ms latency
- Handle cold-start users intelligently

---

## 🧠 Core Features

### 1️⃣ Context-Aware Scoring
- User preference modeling (beverage/dessert affinity)
- Cart value sensitivity
- Meal-time boosting (lunch/dinner)
- Price affordability modeling

### 2️⃣ Cold-Start Router
- Popularity + margin weighted ranking
- Category heuristics
- Preference inference logic

### 3️⃣ Diversity-Aware Ranking
- Max 2 recommendations per category
- Avoid repetitive suggestions

### 4️⃣ Business Optimization Controls
- Margin weight tuning
- Price sensitivity control
- Exploration parameter (ε)

### 5️⃣ Sequential Cart Logic
Example:
Biryani → Suggest Raita  
Raita added → Suggest Dessert  
Dessert added → Suggest Beverage  

### 6️⃣ Experiment Lab
- 14-day A/B simulation
- CTR lift tracking
- AOV uplift visualization

### 7️⃣ Latency & Ops View
- P95 latency breakdown
- Operational checklist
- Failure fallback design

### 8️⃣ Feedback Loop
- Like / Dislike signals
- Bandit-ready adaptation simulation

---

## 🏗️ System Architecture

User App  
→ API Gateway  
→ Feature Store  
→ Candidate Generation  
→ Contextual Scoring Model (LightGBM-style logic)  
→ Re-ranking & Diversity  
→ Response (<200ms)

---

## 📊 Model Evaluation Metrics

- AUC-ROC
- Precision@5
- NDCG@5
- MRR@5
- Cold-Start Precision@5

Business Metrics:
- AOV Lift
- CTR Lift
- Attach Rate
- C2O Improvement

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly

---

## 📂 Project Structure


.
├── dashboard.py
├── requirements.txt
└── README.md


---

## ▶️ How to Run Locally

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Run Streamlit App
streamlit run dashboard.py

The app will open in your browser.

🌐 Deployment

This app can be deployed using:

Streamlit Cloud

Render

Railway

HuggingFace Spaces

🧪 A/B Testing Strategy

Control: Baseline popularity model
Treatment: Context-aware CSAO Engine

Primary Metrics:

AOV lift

Attach rate

CTR

Guardrail Metrics:

Cart abandonment

Latency

User retention

📈 Business Impact (Simulated)

+8–12% AOV Lift

+5% Attach Rate Increase

+3–5% C2O Improvement

Improved cold-start precision

⚠️ Limitations

Synthetic dataset simulation

No real user logs

Simplified profit modeling

Limited embedding representation

🔮 Future Enhancements

Deep sequential models (Transformer-based)

Real-time feature streaming

Multi-armed bandit optimization

Personalization embeddings

Production-grade feature store integration

👤 Author

Nitin Naagar
Zomathon 2026 Participant

📜 License

This project is developed for hackathon evaluation purposes only.


---

# 🔥 Important

After pasting:

1. Replace:

https://github.com/your-username/your-repo-name.git

with your actual repo link.

2. Add a `requirements.txt` file like this:


streamlit
pandas
numpy
plotly


---