# 🎬 Movie Recommendation System

> **Codec Technologies Internship — Project 1**

A movie recommendation engine built using **Content-Based Filtering** and **Item-Based Collaborative Filtering** on the MovieLens dataset.

---

## 🚀 Techniques Used

| Technique | Description |
|---|---|
| **Content-Based Filtering** | TF-IDF on genre tags + cosine similarity |
| **Collaborative Filtering** | Item-item cosine similarity on user rating matrix |

---

## 📦 Dataset

**MovieLens Small** — auto-downloaded on first run (no manual setup needed).
- 9,000+ movies
- 100,000+ ratings
- 600+ users

---

## ⚙️ Setup & Run

```bash
pip install -r requirements.txt
python movie_recommender.py
```

---

## 📊 Output

- Content-based recommendations for any movie title
- Movie-to-movie collaborative recommendations
- User-personalised recommendations based on rating history

---

## 🛠️ Tech Stack

- Python 3.x
- pandas
- scikit-learn (TF-IDF, cosine similarity)
- numpy
