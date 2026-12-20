RANKS = ["rank_history", "rank_covis", "rank_i2v", "rank_view54", "rank_message54"]
SCORES = ["source_count", "history_score", "covis_score", "cosine_i2v", "cosine_54_view", "cosine_54_message"]
SCORES += [f"{key}_{name}" for name in ("i2v", "view54", "message54") for key in ("scores", "fallback")]
PERSONAL = ["user_item_views", "user_item_favorites", "hours_since_last_views", "hours_since_last_favorites"]
ITEM = ["decaypop_score", "item_views", "item_favorites", "item_messages",
        "item_views_24h", "item_favorites_24h", "item_messages_24h"]
PAIR = ["same_location", "covis_favorite", "covis_message"]
USER = ["user_views", "user_favorites", "user_messages"]

EXPERIMENTS = {}
features = []
for name, group in [("62_ranks", RANKS), ("62_scores", SCORES), ("63_personal", PERSONAL),
                    ("64_item", ITEM), ("65_pair", PAIR), ("66_user", USER)]:
    features = features + group
    EXPERIMENTS[name] = features
