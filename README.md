# Movie Recommendation System

A content-based movie recommender built on the [TMDB 5000 Movies dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata).  
It combines **TF-IDF cosine similarity** on movie metadata with an **IMDb-style Bayesian weighted rating** to surface relevant, high-quality suggestions.

**Recommends by:**
- Genre, mood, decade, and runtime preference
- Favourite actors (with soft score boosting)
- Mood-keyword expansion for richer semantic matching
- Serendipity mode to surface hidden gems
- Save results to a `watchlist.txt` (duplicate-safe)

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data files

Place both files in the project directory:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv` *(unzip `tmdb_5000_credits.zip` if needed)*

---

## How to Run

### Option A — Interactive CLI

```bash
python movie_recommendation_system.py
```

You will be prompted for genre, mood, decade, actors, runtime preference, and number of results.

### Option B — Jupyter Notebook

Open `Movie_Recommendation_System.ipynb` and run cells top-to-bottom for worked examples.

### Option C — Import as a module

```python
from movie_recommendation_system import MovieRecommender

rec = MovieRecommender()

# Sci-fi thrillers from the 90s
results = rec.recommend(genre="sci-fi", mood="thrilling", decade="90s", topn=10)
print(results[["title", "release_year", "vote_average"]])

# Save to watchlist
rec.save_watchlist(results)
```

---

## Accepted Input Formats

| Parameter | Examples |
|---|---|
| `genre` | `Action`, `sci-fi`, `drama, comedy` |
| `length_pref` | `short` (<90 min), `medium` (90–150), `long` (>150), `120` (exact ± 20 min) |
| `mood` | `romantic`, `thrilling`, `happy`, `dark`, `sad`, `dystopian`, `sci-fi`, `horror` |
| `decade` | `90s`, `90's`, `1990`, `2000`, `00s` |
| `preferred_actors` | `Brad Pitt, Tom Hanks` |

---

Good luck finding gems!
