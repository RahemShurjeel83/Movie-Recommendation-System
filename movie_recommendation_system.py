"""
Movie Recommendation System
===========================
Content-based recommender using TF-IDF cosine similarity on
TMDB (The Movie Database) metadata, with a Bayesian weighted
rating fallback.
"""

import os
import sys
import ast
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


# Mood → representative keywords used to expand TF-IDF queries
MOOD_KEYWORDS: dict[str, list[str]] = {
    "romantic":  ["love", "romance", "relationship", "romantic", "affair", "passion"],
    "thrilling": ["thrill", "suspense", "chase", "edge", "tense", "mystery"],
    "happy":     ["uplift", "feel-good", "joy", "funny", "cheerful", "heartwarming"],
    "dark":      ["dark", "grim", "sinister", "haunting", "murder"],
    "sad":       ["tragic", "melancholy", "tearjerker", "loss", "heartbreaking"],
    "dystopian": ["dystopian", "post-apocalyptic", "oppression", "survival", "totalitarian"],
    "sci-fi":    ["space", "alien", "robot", "futuristic", "science fiction", "sci-fi"],
    "horror":    ["horror", "possession", "ghost", "slasher", "terror"],
}


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _parse_json_column(s, key: str = "name") -> list[str]:
    """Extract values for `key` from a JSON-encoded list-of-dicts cell."""
    if pd.isna(s):
        return []
    try:
        items = ast.literal_eval(s)
        if isinstance(items, list):
            return [
                d.get(key, "").strip()
                for d in items
                if isinstance(d, dict) and d.get(key)
            ]
    except Exception:
        pass
    # Regex fallback for malformed strings
    for pattern in (r"'name':\s*'([^']+)'", r'"name":\s*"([^"]+)"'):
        names = re.findall(pattern, str(s))
        if names:
            return [n.strip() for n in names]
    return []


def _top_cast(cast_str, n: int = 3) -> list[str]:
    """Return names of the top-n billed cast members."""
    if pd.isna(cast_str):
        return []
    try:
        items = ast.literal_eval(cast_str)
        if isinstance(items, list):
            return [
                d.get("name", "").strip()
                for d in items[:n]
                if isinstance(d, dict) and d.get("name")
            ]
    except Exception:
        pass
    names = re.findall(r"'name':\s*'([^']+)'", str(cast_str))
    return names[:n] if names else []


def _parse_decade(value) -> int | None:
    """
    Parse a decade string or number into an integer start year.

    Accepted: '1990', '1990s', '90', '90s', "90's", 2000, '00s', etc.
    Returns a snapped decade start (e.g. 1990) or None on failure.
    """
    if value is None:
        return None
    s = (
        str(value)
        .strip()
        .lower()
        .replace("'s", "")   # "90's" → "90"
        .replace("s", "")    # "90s"  → "90"
        .replace("'", "")    # stray apostrophes
        .strip()
    )
    try:
        year = int(s)
    except ValueError:
        return None
    # Expand two-digit shorthands:
    #   90 → 1990,  80 → 1980  (>= 30 assumed 1900s)
    #   00 → 2000,  10 → 2010  (< 30 assumed 2000s)
    if year < 100:
        year += 1900 if year >= 30 else 2000
    return (year // 10) * 10  # snap to decade boundary


def _parse_length(value) -> tuple | None:
    """
    Parse a length preference into a (kind, val) tuple.

      ("lt",    90)         – 'short'
      ("range", (90, 150))  – 'medium'
      ("gt",    150)        – 'long'
      ("approx", N)         – exact minutes ± 20
      None                  – unrecognised input
    """
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("short", "s"):
            return ("lt", 90)
        if v in ("medium", "med", "m"):
            return ("range", (90, 150))
        if v in ("long", "l"):
            return ("gt", 150)
        try:
            return ("approx", int(v))
        except ValueError:
            return None
    if isinstance(value, (int, float)):
        return ("approx", int(value))
    return None


def _tokenize_genres(genre_input: str) -> list[str]:
    """Split on common delimiters; return lowercase tokens."""
    if not genre_input:
        return []
    tokens = re.split(r"[,+/|;&]", genre_input.lower())
    return [t.strip() for t in tokens if t.strip()]


def _tokenize_actors(actor_input: str) -> list[str]:
    """Split a comma-separated actor string into a name list."""
    if not actor_input:
        return []
    return [a.strip() for a in actor_input.split(",") if a.strip()]


def _genre_match(genre_list, tokens: list[str]) -> bool:
    """True if any token is a substring of any genre in genre_list."""
    if not isinstance(genre_list, list) or not tokens:
        return False
    low = [g.lower() for g in genre_list]
    return any(tok in g for tok in tokens for g in low)


def _bayesian_rating(vote_count: float, vote_average: float,
                     C: float, m: float) -> float:
    """IMDb-style Bayesian weighted rating."""
    v = float(vote_count or 0)
    R = float(vote_average or 0)
    if v == 0 and m == 0:
        return R
    return (v / (v + m)) * R + (m / (m + v)) * C


# ---------------------------------------------------------------------------
# Recommender class
# ---------------------------------------------------------------------------

class MovieRecommender:
    """
    Content-based movie recommender using TF-IDF cosine similarity,
    enriched by a Bayesian weighted rating for unqueried fallback.

    Usage
    -----
    rec = MovieRecommender()
    df  = rec.recommend(genre="sci-fi", mood="thrilling", decade="90s")
    rec.save_watchlist(df)
    """

    def __init__(
        self,
        movies_csv: str = "tmdb_5000_movies.csv",
        credits_csv: str = "tmdb_5000_credits.csv",
    ) -> None:
        for path in (movies_csv, credits_csv):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing data file: '{path}'. "
                    "Both CSV files must be present in the working directory."
                )
        self._build(movies_csv, credits_csv)

    # ------------------------------------------------------------------
    # Data loading & feature engineering
    # ------------------------------------------------------------------

    def _build(self, movies_csv: str, credits_csv: str) -> None:
        movies = pd.read_csv(movies_csv)
        credits = pd.read_csv(credits_csv)

        # Parse JSON-encoded genre column
        movies["genres_list"] = movies["genres"].apply(
            lambda s: [x.lower() for x in _parse_json_column(s)]
        )

        # Runtime — preserve NaN instead of imputing a fake value
        if "runtime" not in movies.columns:
            movies["runtime"] = np.nan
        movies["runtime"] = pd.to_numeric(movies["runtime"], errors="coerce")

        movies["release_date"] = pd.to_datetime(
            movies["release_date"], errors="coerce"
        )
        movies["release_year"] = movies["release_date"].dt.year

        # Top 3 billed actors from credits
        credits["top_actors"] = credits["cast"].apply(_top_cast)

        # Merge on numeric ID for reliability
        movies["_id"] = pd.to_numeric(movies["id"], errors="coerce")
        credits["_id"] = pd.to_numeric(credits["movie_id"], errors="coerce")
        df = pd.merge(
            movies,
            credits[["_id", "top_actors"]],
            on="_id",
            how="left",
        ).reset_index(drop=True)

        df["top_actors"] = df["top_actors"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        df["title"] = df["title"].fillna("").astype(str)
        df["overview"] = df["overview"].fillna("").astype(str)

        # Normalised lookup strings (spaces removed for substring matching)
        df["_genres_str"] = df["genres_list"].apply(
            lambda gl: " ".join(g.replace(" ", "") for g in gl) if gl else ""
        )
        df["_actors_str"] = df["top_actors"].apply(
            lambda al: " ".join(a.lower().replace(" ", "") for a in al) if al else ""
        )

        # Combined metadata text fed into TF-IDF
        df["_meta"] = df.apply(self._build_metadata, axis=1)

        # Vote columns — handle missing gracefully
        for col in ("vote_average", "vote_count"):
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Bayesian weighted rating
        C = df["vote_average"].mean()
        m = df["vote_count"].quantile(0.70)
        df["_score_base"] = df.apply(
            lambda r: _bayesian_rating(r["vote_count"], r["vote_average"], C, m),
            axis=1,
        )

        self.df = df
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=6000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(df["_meta"])

    @staticmethod
    def _build_metadata(row) -> str:
        parts = [row["title"], row["overview"]]
        if row["genres_list"]:
            parts.append(" ".join(row["genres_list"]))
        if row["top_actors"]:
            parts.append(" ".join(row["top_actors"]))
        return " ".join(p for p in parts if p).lower()

    # ------------------------------------------------------------------
    # Recommendation API
    # ------------------------------------------------------------------

    def recommend(
        self,
        genre: str | None = None,
        length_pref: str | int | None = None,
        preferred_actors: str | None = None,
        mood: str | None = None,
        decade: str | int | None = None,
        topn: int = 10,
        actor_boost: float = 0.12,
        serendipity: bool = False,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """
        Return up to `topn` recommended movies as a DataFrame.

        Filters are progressively relaxed in order
        (length → decade → genre → mood) when no candidates remain.

        Parameters
        ----------
        genre            : e.g. "Action", "sci-fi, thriller"
        length_pref      : "short" | "medium" | "long" | minutes (int)
        preferred_actors : comma-separated, e.g. "Brad Pitt, Tom Hanks"
        mood             : one of the keys in MOOD_KEYWORDS
        decade           : "90s" | "1990" | 90 | "2000s" …
        topn             : number of results
        actor_boost      : additive score bonus when an actor matches
        serendipity      : shuffle top results to surface hidden gems
        random_seed      : for reproducibility
        """
        np.random.seed(random_seed)
        topn = max(1, int(topn))

        df = self.df
        genre_tokens = _tokenize_genres(genre)
        actor_list = _tokenize_actors(preferred_actors)
        length = _parse_length(length_pref)
        decade_start = _parse_decade(decade)
        mood_key = (
            mood.strip().lower()
            if isinstance(mood, str) and mood.strip()
            else None
        )

        use_length = length is not None
        use_decade = decade_start is not None
        use_genre = bool(genre_tokens)
        use_mood = bool(mood_key)

        for _ in range(6):
            mask = np.ones(len(df), dtype=bool)

            if use_genre:
                mask &= df["genres_list"].apply(
                    lambda gl: _genre_match(gl, genre_tokens)
                ).values

            if use_length:
                kind, val = length
                rt = df["runtime"]
                valid = rt.notna()          # never match movies with unknown runtime
                if kind == "lt":
                    mask &= valid & (rt < val)
                elif kind == "gt":
                    mask &= valid & (rt > val)
                elif kind == "range":
                    lo, hi = val
                    mask &= valid & rt.between(lo, hi, inclusive="both")
                elif kind == "approx":
                    lo, hi = max(0, val - 20), val + 20
                    mask &= valid & rt.between(lo, hi, inclusive="both")

            if use_decade:
                mask &= df["release_year"].between(
                    decade_start, decade_start + 9
                )

            candidate_idx = np.where(mask)[0]

            # Progressively relax filters when no candidates remain
            if candidate_idx.size == 0:
                if use_length:
                    use_length = False
                    continue
                if use_decade:
                    use_decade = False
                    continue
                if use_genre:
                    use_genre = False
                    continue
                if use_mood:
                    use_mood = False
                    continue
                # All filters exhausted — use the full catalogue
                candidate_idx = np.arange(len(df))

            # Build TF-IDF query string
            q_parts: list[str] = []
            if use_genre:
                q_parts.extend(genre_tokens)
            if actor_list:
                q_parts.extend(actor_list)
            if use_mood and mood_key:
                q_parts.append(mood_key)
                q_parts.extend(MOOD_KEYWORDS.get(mood_key, []))  # keyword expansion
            query = " ".join(q_parts).strip().lower()

            # Base scores
            if query:
                q_vec = self.vectorizer.transform([query])
                cosine_all = linear_kernel(q_vec, self.tfidf_matrix).flatten()
                scores = cosine_all[candidate_idx].copy()
            else:
                scores = df["_score_base"].values[candidate_idx].copy()

            # Soft actor boost
            if actor_list:
                actor_norm = [a.lower().replace(" ", "") for a in actor_list]
                hits = df.iloc[candidate_idx]["_actors_str"].apply(
                    lambda s: float(any(a in s for a in actor_norm))
                ).values
                scores = scores + hits * actor_boost

            # Slight recency bias — never dominates the content score
            years = (
                df.iloc[candidate_idx]["release_year"]
                .fillna(1900)
                .values.astype(float)
            )
            max_year = float(np.nanmax(years)) if years.size else 1900.0
            if max_year > 1900:
                recency = (years - 1900) / (max_year - 1900 + 1e-9)
                scores = scores * (0.85 + 0.15 * recency)

            effective_n = min(topn, len(candidate_idx))
            if effective_n <= 0:
                continue

            top_pos = np.argsort(scores)[::-1][:effective_n]

            # Serendipity: shuffle top_pos so scores stay aligned with movies
            if serendipity and len(top_pos) > 1:
                perm = np.random.permutation(len(top_pos))
                top_pos = top_pos[perm]

            selected = candidate_idx[top_pos]
            result_scores = scores[top_pos]

            results = df.iloc[selected].copy().reset_index(drop=True)
            results["score"] = result_scores

            if not serendipity:
                results = results.sort_values(
                    "score", ascending=False
                ).reset_index(drop=True)

            out_cols = [
                "title", "score", "genres_list", "top_actors",
                "runtime", "release_year", "vote_average", "overview",
            ]
            for col in out_cols:
                if col not in results.columns:
                    results[col] = np.nan
            return results[out_cols].reset_index(drop=True)

        # Hard fallback: top N by Bayesian weighted rating
        return (
            df.sort_values("_score_base", ascending=False)
            .head(topn)[["title", "_score_base"]]
            .rename(columns={"_score_base": "score"})
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------

    def save_watchlist(
        self, df_recs: pd.DataFrame, filename: str = "watchlist.txt"
    ) -> None:
        """Append recommendations to a watchlist file, skipping duplicates."""
        if df_recs is None or df_recs.empty:
            print("Nothing to save.")
            return

        existing: set[str] = set()
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as fh:
                existing = {line.strip() for line in fh if line.strip()}

        added = 0
        with open(filename, "a", encoding="utf-8") as fh:
            for _, row in df_recs.iterrows():
                year = (
                    str(int(row["release_year"]))
                    if pd.notna(row.get("release_year"))
                    else "Unknown"
                )
                entry = f"{row['title']} ({year})"
                if entry not in existing:
                    fh.write(entry + "\n")
                    existing.add(entry)
                    added += 1

        skipped = len(df_recs) - added
        msg = f"Saved {added} movie(s) to '{filename}'."
        if skipped:
            msg += f" ({skipped} already present, skipped.)"
        print(msg)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 44)
    print("      Movie Recommendation System")
    print("=" * 44)

    try:
        rec = MovieRecommender()
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    genre = input(
        "Genre (Action / Comedy / Drama / Horror / Sci-Fi / Dystopian) "
        "[Enter to skip]: "
    ).strip() or None

    length_pref = input(
        "Length (short / medium / long / minutes as a number) "
        "[Enter to skip]: "
    ).strip() or None

    actors = input(
        "Favourite actors, comma-separated (e.g. Brad Pitt, Tom Hanks) "
        "[Enter to skip]: "
    ).strip() or None

    mood = input(
        "Mood (romantic / thrilling / happy / dark / sad / "
        "dystopian / sci-fi / horror) [Enter to skip]: "
    ).strip() or None

    decade_raw = input(
        "Decade (e.g. 90s, 1990, 80's, 2000) [Enter to skip]: "
    ).strip() or None

    if decade_raw:
        parsed_d = _parse_decade(decade_raw)
        if parsed_d is None:
            print(f"  [!] Could not parse decade '{decade_raw}' — filter skipped.")
            decade_raw = None
        else:
            print(f"  -> Filtering to the {parsed_d}s")

    try:
        topn = max(1, int(input("How many recommendations? [default 10]: ").strip() or "10"))
    except ValueError:
        topn = 10

    serendipity = (
        input("Shuffle to discover hidden gems? (y/n) [default n]: ")
        .strip()
        .lower()
        .startswith("y")
    )

    print("\nGenerating recommendations...\n")
    recs = rec.recommend(
        genre=genre,
        length_pref=length_pref,
        preferred_actors=actors,
        mood=mood,
        decade=decade_raw,
        topn=topn,
        serendipity=serendipity,
    )

    if recs is None or recs.empty:
        print("No movies found. Try relaxing some filters.")
        return

    for i, row in recs.iterrows():
        year = int(row["release_year"]) if pd.notna(row["release_year"]) else "Unknown"
        genres = (
            ", ".join(row["genres_list"])
            if isinstance(row["genres_list"], list)
            else str(row["genres_list"])
        )
        cast = (
            ", ".join(row["top_actors"])
            if isinstance(row["top_actors"], list)
            else str(row["top_actors"])
        )
        runtime = (
            f"{int(row['runtime'])} min" if pd.notna(row["runtime"]) else "N/A"
        )
        print(f"{i + 1:>2}. {row['title']} ({year})")
        print(f"      Genres  : {genres}")
        print(f"      Cast    : {cast}")
        print(f"      Runtime : {runtime}  |  Rating: {row['vote_average']:.1f}")
        print(f"      Score   : {row['score']:.4f}")
        print()

    if input("Save to watchlist.txt? (y/n): ").strip().lower().startswith("y"):
        rec.save_watchlist(recs)


if __name__ == "__main__":
    main()
