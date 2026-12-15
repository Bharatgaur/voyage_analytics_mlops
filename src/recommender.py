import logging

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

class HotelRecommender:
    """
    Hybrid hotel recommendation system.

    Approach
    --------
    1. Content-Based Filtering: Uses hotel attributes (place, price range, avg days)
       to find hotels similar to what the user has booked before.
    2. Collaborative Filtering (User-Based): Builds a user-item matrix
       (users × hotels) based on booking frequency and uses cosine similarity
       to find like-minded users and recommend their hotels.

    The final recommendation blends both approaches.
    """

    def __init__(self):
        self.user_item_matrix     = None
        self.user_similarity      = None
        self.content_matrix       = None
        self.hotel_features       = None
        self.hotel_list           = None
        self.user_list            = None
        self.hotel_content_index  = None

    # ── Train ────────────────────────────────────────────────────────────────
    def fit(self, rec_df: pd.DataFrame) -> "HotelRecommender":
        """
        Build both user-item and content matrices from the enriched hotel DataFrame.

        Parameters
        ----------
        rec_df : output of prepare_recommendation_data()
        """
        logger.info("Building recommendation matrices …")

        # ── Collaborative Filtering: User-Item matrix ──────────────────────
        # Value = number of times user booked that hotel
        self.user_item_matrix = (
            rec_df.groupby(["userCode", "hotel_name"])["travelCode"]
            .count()
            .unstack(fill_value=0)
        )

        self.user_list  = self.user_item_matrix.index.tolist()
        self.hotel_list = self.user_item_matrix.columns.tolist()

        # Normalise rows (per user) — without this, users who simply made
        # more total bookings would dominate cosine similarity purely due to
        # larger vector magnitude, not because their *taste* is more similar.
        norm = self.user_item_matrix.values.astype(float)
        row_sums = norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # avoid div by zero
        norm /= row_sums

        self.user_similarity = cosine_similarity(norm)

        # ── Content-Based Filtering: Hotel feature matrix ──────────────────
        hotel_agg = (
            rec_df.groupby("hotel_name")
            .agg(
                avg_price  = ("price", "mean"),
                avg_days   = ("days",  "mean"),
                booking_ct = ("travelCode", "count"),
            )
            .reset_index()
        )

        # Normalise for cosine similarity
        scaler = MinMaxScaler()
        hotel_agg[["avg_price_n", "avg_days_n", "booking_ct_n"]] = scaler.fit_transform(
            hotel_agg[["avg_price", "avg_days", "booking_ct"]]
        )

        self.hotel_features = hotel_agg
        feature_mat = hotel_agg[["avg_price_n", "avg_days_n", "booking_ct_n"]].values
        self.content_matrix = cosine_similarity(feature_mat)
        self.hotel_content_index = {name: i for i, name in enumerate(hotel_agg["hotel_name"])}

        logger.info("  User-item matrix: %s", self.user_item_matrix.shape)
        logger.info("  Content matrix  : %s", self.content_matrix.shape)
        return self

    # ── Collaborative Recommendation ──────────────────────────────────────────
    def recommend_collaborative(self, user_code: int, top_n: int = 5) -> list[dict]:
        """
        Find the most similar users and recommend hotels they booked
        that the target user has NOT booked.
        """
        if user_code not in self.user_list:
            logger.warning("User %d not in training data — returning popular hotels.", user_code)
            return self._popular_hotels(top_n)

        user_idx  = self.user_list.index(user_code)
        sim_scores = self.user_similarity[user_idx]

        # Get top-10 similar users (exclude self)
        similar_idx = np.argsort(sim_scores)[::-1][1:11]
        similar_scores = sim_scores[similar_idx]

        # Weighted sum of their hotel bookings
        hotel_scores = np.zeros(len(self.hotel_list))
        for idx, score in zip(similar_idx, similar_scores):
            hotel_scores += score * self.user_item_matrix.iloc[idx].values

        # Zero out hotels the user already booked
        user_bookings = self.user_item_matrix.loc[user_code].values
        hotel_scores[user_bookings > 0] = 0

        # Top N
        top_idx = np.argsort(hotel_scores)[::-1][:top_n]
        recommendations = []
        for i in top_idx:
            hname = self.hotel_list[i]
            info  = self.hotel_features[self.hotel_features["hotel_name"] == hname]
            recommendations.append({
                "hotel_name"  : hname,
                "score"       : round(float(hotel_scores[i]), 4),
                "avg_price"   : round(float(info["avg_price"].values[0]), 2) if len(info) else 0,
                "avg_days"    : round(float(info["avg_days"].values[0]),  2) if len(info) else 0,
                "method"      : "collaborative_filtering",
            })
        return recommendations

    # ── Content-Based Recommendation ─────────────────────────────────────────
    def recommend_content_based(self, hotel_name: str, top_n: int = 5) -> list[dict]:
        """
        Recommend hotels similar in price and stay duration to a given hotel.
        """
        if hotel_name not in self.hotel_content_index:
            logger.warning("Hotel '%s' not found — returning popular hotels.", hotel_name)
            return self._popular_hotels(top_n)

        idx = self.hotel_content_index[hotel_name]
        sim_scores = self.content_matrix[idx]
        top_idx = np.argsort(sim_scores)[::-1][1:top_n + 1]

        recommendations = []
        for i in top_idx:
            row = self.hotel_features.iloc[i]
            recommendations.append({
                "hotel_name": row["hotel_name"],
                "similarity": round(float(sim_scores[i]), 4),
                "avg_price" : round(float(row["avg_price"]), 2),
                "avg_days"  : round(float(row["avg_days"]),  2),
                "method"    : "content_based_filtering",
            })
        return recommendations

    # ── Hybrid ───────────────────────────────────────────────────────────────
    def recommend_hybrid(self, user_code: int, top_n: int = 5) -> list[dict]:
        """
        Blend collaborative and content-based recommendations.
        """
        collab  = self.recommend_collaborative(user_code, top_n)
        if not collab:
            return self._popular_hotels(top_n)

        # Use the top collaborative result as seed for content-based.
        # Rationale: collaborative filtering captures "users like you booked
        # this", while content-based then finds hotels *similar to that one*
        # (by price/duration) — broadening the recommendation pool beyond
        # what similar users have literally booked, while staying anchored
        # to the most personally relevant signal.
        seed_hotel = collab[0]["hotel_name"]
        content    = self.recommend_content_based(seed_hotel, top_n)

        # Merge and deduplicate
        seen   = set()
        merged = []
        for rec in collab + content:
            if rec["hotel_name"] not in seen:
                seen.add(rec["hotel_name"])
                merged.append(rec)

        return merged[:top_n]

    # ── Popularity fallback ───────────────────────────────────────────────────
    def _popular_hotels(self, top_n: int) -> list[dict]:
        """Return the most frequently booked hotels as a fallback."""
        top = (
            self.hotel_features
            .sort_values("booking_ct", ascending=False)
            .head(top_n)
        )
        return [
            {
                "hotel_name": row["hotel_name"],
                "score"     : round(float(row["booking_ct"]), 0),
                "avg_price" : round(float(row["avg_price"]), 2),
                "avg_days"  : round(float(row["avg_days"]),  2),
                "method"    : "popularity_fallback",
            }
            for _, row in top.iterrows()
        ]
