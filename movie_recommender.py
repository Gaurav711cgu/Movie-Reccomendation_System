"""
╔══════════════════════════════════════════════════════════╗
║  MOVIE RECOMMENDATION SYSTEM                             ║
║  Codec Technologies Internship — Project 1               ║
║  Techniques: Content-Based + Collaborative Filtering     ║
║  Dataset:    MovieLens Small (auto-downloaded)           ║
║  Run:        python movie_recommender.py                 ║
╚══════════════════════════════════════════════════════════╝
"""

import os, zipfile, urllib.request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── 1. Download dataset (only runs once) ──────────────────────

def download_dataset():
    if not os.path.exists("ml-latest-small"):
        print("Downloading MovieLens Small dataset...")
        urllib.request.urlretrieve(
            "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
            "ml-latest-small.zip"
        )
        with zipfile.ZipFile("ml-latest-small.zip") as z:
            z.extractall(".")
        os.remove("ml-latest-small.zip")
        print("Dataset ready.\n")


# ── 2. Load CSVs ───────────────────────────────────────────────

def load_data():
    movies  = pd.read_csv("ml-latest-small/movies.csv")
    ratings = pd.read_csv("ml-latest-small/ratings.csv")
    print(f"Loaded {len(movies):,} movies | {len(ratings):,} ratings | "
          f"{ratings['userId'].nunique():,} users\n")
    return movies, ratings


# ── 3. Content-Based Recommender ──────────────────────────────

class ContentBasedRecommender:
    """
    Converts genre tags into TF-IDF vectors, then finds
    movies with the highest cosine similarity to a given title.
    """
    def __init__(self, movies_df):
        self.movies = movies_df.copy().reset_index(drop=True)
        self.movies["features"] = (
            self.movies["genres"].fillna("").str.replace("|", " ", regex=False)
        )
        tfidf        = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(self.movies["features"])
        self.cosine_sim   = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.title_to_idx = pd.Series(
            self.movies.index, index=self.movies["title"]
        ).drop_duplicates()

    def recommend(self, title, n=5):
        if title not in self.title_to_idx:
            matches = [t for t in self.title_to_idx.index if title.lower() in t.lower()]
            if matches:
                print(f"Did you mean: {matches[:3]}")
            raise ValueError(f"'{title}' not found.")

        idx        = self.title_to_idx[title]
        sim_scores = sorted(enumerate(self.cosine_sim[idx]),
                            key=lambda x: x[1], reverse=True)[1:n+1]
        result = self.movies.iloc[[i for i,_ in sim_scores]][["title","genres"]].copy()
        result["similarity"] = [round(s,4) for _,s in sim_scores]
        return result.reset_index(drop=True)


# ── 4. Collaborative Filtering Recommender ─────────────────────

class CollaborativeRecommender:
    """
    Item-based collaborative filtering.
    Builds a user×movie matrix and computes movie-movie
    similarity from how users rated them.
    """
    def __init__(self, ratings_df, movies_df):
        self.movies = movies_df.copy()
        # Only keep movies with 50+ ratings for reliable similarity
        popular     = ratings_df.groupby("movieId").filter(lambda x: len(x) >= 50)
        self.matrix = popular.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)
        item_sim         = cosine_similarity(self.matrix.T)
        self.item_sim_df = pd.DataFrame(item_sim,
                                        index=self.matrix.columns,
                                        columns=self.matrix.columns)
        print(f"Matrix: {self.matrix.shape[0]} users × {self.matrix.shape[1]} movies\n")

    def recommend_for_movie(self, movie_id, n=5):
        sim = (self.item_sim_df[movie_id]
                   .drop(movie_id)
                   .sort_values(ascending=False)
                   .head(n))
        result = self.movies[self.movies["movieId"].isin(sim.index)].copy().set_index("movieId")
        result["similarity"] = sim.round(4)
        return result[["title","genres","similarity"]].sort_values("similarity", ascending=False)

    def recommend_for_user(self, user_id, n=5):
        user_ratings = self.matrix.loc[user_id]
        rated_ids    = user_ratings[user_ratings > 0].index.tolist()
        scores       = pd.Series(0.0, index=self.matrix.columns)
        for mid in rated_ids:
            sim    = self.item_sim_df[mid].drop(rated_ids, errors="ignore")
            scores = scores.add(sim * user_ratings[mid], fill_value=0)
        top    = scores.drop(rated_ids, errors="ignore").sort_values(ascending=False).head(n)
        result = self.movies[self.movies["movieId"].isin(top.index)].copy().set_index("movieId")
        result["predicted_score"] = top.round(4)
        return result[["title","genres","predicted_score"]].sort_values("predicted_score", ascending=False)


# ── 5. Run demo ────────────────────────────────────────────────

if __name__ == "__main__":
    download_dataset()
    movies, ratings = load_data()

    print("=" * 55)
    print("  CONTENT-BASED FILTERING")
    print("=" * 55)
    cb = ContentBasedRecommender(movies)

    for title in ["Toy Story (1995)", "The Dark Knight (2008)", "Pulp Fiction (1994)"]:
        print(f"\n Movies similar to '{title}':")
        print(cb.recommend(title, n=5).to_string(index=False))

    print("\n" + "=" * 55)
    print("  COLLABORATIVE FILTERING")
    print("=" * 55)
    cf = CollaborativeRecommender(ratings, movies)

    print("\n Movies often rated like Toy Story (id=1):")
    print(cf.recommend_for_movie(1, n=5).to_string())

    print("\n Top picks for User 1:")
    print(cf.recommend_for_user(1, n=5).to_string())
