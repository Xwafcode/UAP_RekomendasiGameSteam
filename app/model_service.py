import html
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BBCODE_RE = re.compile(
    r"\[(?:/?(?:b|i|u|s|h1|h2|h3|spoiler|quote|code|list|olist|table|tr|th|td|noparse|hr|\*)|url=[^\]]*|/url|img\][^\[]*\[/img)\]",
    re.IGNORECASE,
)
BRACKET_TAG_RE = re.compile(r"\[/?[a-z0-9_=:/.-]{1,30}\]", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_SPACE_RE = re.compile(r"\s+")
LSTM_CLEAN_RE = re.compile(r"[^a-z0-9'\s]")


def clean_for_transformer(text: str) -> str:
    t = html.unescape(str(text))
    t = BBCODE_RE.sub(" ", t)
    t = BRACKET_TAG_RE.sub(" ", t)
    t = HTML_TAG_RE.sub(" ", t)
    t = CTRL_CHAR_RE.sub(" ", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return t


def clean_for_lstm(text: str) -> str:
    t = text.lower()
    t = LSTM_CLEAN_RE.sub(" ", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return t


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
        pooling: str = "last",
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pooling = pooling
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_dim * (2 if bidirectional else 1)
        if pooling == "mean_max":
            feat_dim *= 2
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed_dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        if self.pooling == "last":
            idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, out.size(-1))
            feat = out.gather(1, idx).squeeze(1)
        else:
            mask = (input_ids != self.pad_idx).unsqueeze(-1)
            mask_f = mask.to(out.dtype)
            mean_pool = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            masked_out = out.masked_fill(~mask, -1e4)
            max_pool = masked_out.max(dim=1).values
            feat = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(feat).squeeze(-1)


class SentimentModelService:
    def __init__(self, root_dir: Path | None = None):
        self.root_dir = root_dir or Path(__file__).resolve().parent.parent
        self.models_dir = self.root_dir / "models"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.lstm_model = None
        self.lstm_vocab = None
        self.lstm_config = None
        self.lstm_error = None

        self.distilbert_model = None
        self.distilbert_tokenizer = None
        self.distilbert_source = None
        self.distilbert_error = None

        self.recommender = None
        self.recommender_error = None

        self.blocks_data = None
        self.blocks_vocab_map = None
        self.blocks_embeddings = None
        self.blocks_error = None

        self.game_stats = None
        self.game_stats_error = None

        self._explainer = None

        self._load_lstm()
        self._load_distilbert()
        self._load_recommender()
        self._load_blocks_model()
        self._load_game_stats()

    def _load_lstm(self):
        cfg_path = self.models_dir / "lstm_config.json"
        vocab_path = self.models_dir / "lstm_vocab.json"
        weights_path = self.models_dir / "lstm_best.pt"

        if not (cfg_path.exists() and vocab_path.exists() and weights_path.exists()):
            self.lstm_error = "Berkas bobot atau konfigurasi LSTM belum tersedia di folder models."
            return

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.lstm_config = json.load(f)
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab_data = json.load(f)
            self.lstm_vocab = vocab_data["vocab"]

            model = LSTMClassifier(
                vocab_size=self.lstm_config["vocab_size"],
                embed_dim=self.lstm_config["embed_dim"],
                hidden_dim=self.lstm_config["hidden_dim"],
                num_layers=self.lstm_config["num_layers"],
                dropout=self.lstm_config["dropout"],
                bidirectional=self.lstm_config["bidirectional"],
                pooling=self.lstm_config["pooling"],
                pad_idx=self.lstm_config["pad_idx"],
            )
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.lstm_model = model
        except Exception as exc:
            self.lstm_error = f"Gagal memuat model LSTM: {exc}"

    def _load_distilbert(self):
        env_model_id = os.environ.get("DISTILBERT_MODEL_ID", "").strip()
        local_model_dir = self.models_dir / "distilbert_best"

        if env_model_id:
            model_source = env_model_id
        elif local_model_dir.exists() and (local_model_dir / "config.json").exists():
            model_source = str(local_model_dir)
        else:
            self.distilbert_error = (
                "Model DistilBERT belum dikonfigurasi. Atur variabel lingkungan "
                "DISTILBERT_MODEL_ID ke repositori Hugging Face Hub atau simpan bobot "
                "hasil Colab di folder models/distilbert_best."
            )
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.distilbert_tokenizer = AutoTokenizer.from_pretrained(model_source)
            self.distilbert_model = AutoModelForSequenceClassification.from_pretrained(model_source)
            self.distilbert_model.to(self.device)
            self.distilbert_model.eval()
            self.distilbert_source = model_source
        except Exception as exc:
            self.distilbert_error = f"Gagal memuat model DistilBERT dari {model_source}: {exc}"

    def _load_blocks_model(self):
        blocks_path = self.models_dir / "semantris_blocks.joblib"
        if not blocks_path.exists():
            self.blocks_error = "Model asosiasi kata Semantris Blocks belum tersedia di folder models."
            return
        try:
            import joblib

            data = joblib.load(blocks_path)
            vocab = data["vocab"]
            self.blocks_data = data
            self.blocks_vocab_map = {w: i for i, w in enumerate(vocab)}
            self.blocks_embeddings = data["embeddings"].astype(np.float32)
        except Exception as exc:
            self.blocks_error = f"Gagal memuat model Semantris Blocks: {exc}"

    def _load_game_stats(self):
        stats_path = self.models_dir / "game_stats.joblib"
        if not stats_path.exists():
            self.game_stats_error = "Data statistik per game belum tersedia di folder models."
            return
        try:
            import joblib

            self.game_stats = joblib.load(stats_path)
        except Exception as exc:
            self.game_stats_error = f"Gagal memuat statistik per game: {exc}"

    def get_stats_games_list(self) -> dict:
        if self.game_stats is None:
            raise RuntimeError(self.game_stats_error or "Data statistik per game tidak tersedia.")
        return {
            "total_reviews_all": self.game_stats["total_reviews_all"],
            "total_games": self.game_stats["total_games"],
            "games": self.game_stats["summary_list"],
        }

    def get_single_game_stats(self, app_id: str, sentiment: str = "all", query: str = "") -> dict:
        if self.game_stats is None:
            raise RuntimeError(self.game_stats_error or "Data statistik per game tidak tersedia.")
        record = self.game_stats["games"].get(str(app_id))
        if record is None:
            raise KeyError("Game tidak ditemukan dalam data statistik.")

        mode = str(sentiment).strip().lower()
        if mode == "pos":
            reviews = list(record["pos_samples"])
        elif mode == "neg":
            reviews = list(record["neg_samples"])
        else:
            mode = "all"
            reviews = []
            max_len = max(len(record["pos_samples"]), len(record["neg_samples"]))
            for idx in range(max_len):
                if idx < len(record["pos_samples"]):
                    reviews.append(record["pos_samples"][idx])
                if idx < len(record["neg_samples"]):
                    reviews.append(record["neg_samples"][idx])

        q = str(query).strip().lower()
        if q:
            reviews = [r for r in reviews if q in r["text"].lower()]

        payload = {k: v for k, v in record.items() if k not in ("pos_samples", "neg_samples")}
        payload["filter_sentiment"] = mode
        payload["filter_query"] = query
        payload["available_sample_counts"] = {
            "all": len(record["pos_samples"]) + len(record["neg_samples"]),
            "pos": len(record["pos_samples"]),
            "neg": len(record["neg_samples"]),
        }
        payload["reviews"] = reviews
        return payload

    def get_blocks_words(self) -> dict:
        if self.blocks_data is None:
            raise RuntimeError(self.blocks_error or "Model Semantris Blocks tidak tersedia.")
        return {
            "board_pool": self.blocks_data["board_pool"],
            "vocab_size": len(self.blocks_data["vocab"]),
        }

    def rank_blocks_words(self, clue: str, board_words: list[str]) -> dict:
        if self.blocks_data is None or self.blocks_vocab_map is None or self.blocks_embeddings is None:
            raise RuntimeError(self.blocks_error or "Model Semantris Blocks tidak tersedia.")

        raw = str(clue).strip().lower()
        tokens = re.findall(r"[a-z]{2,16}", raw)
        if not tokens:
            raise ValueError("Ketik satu kata atau frasa bahasa Inggris sebagai petunjuk.")

        unique_board = []
        seen = set()
        for w in board_words:
            wl = str(w).strip().lower()
            if wl and wl in self.blocks_vocab_map and wl not in seen:
                unique_board.append(wl)
                seen.add(wl)

        if not unique_board:
            raise ValueError("Tidak ada kata aktif pada papan permainan.")

        exact_used = [t for t in tokens if t in seen]
        if exact_used:
            raise ValueError(f"Jangan mengetik kata yang persis sama di papan ({', '.join(exact_used)}).")

        known_tokens = [t for t in tokens if t in self.blocks_vocab_map]
        if not known_tokens:
            return {
                "clue": clue,
                "matched": False,
                "best_word": None,
                "best_score": 0.0,
                "rankings": [],
                "message": "Kata tersebut belum ada di kosakata ulasan Steam. Coba kata bahasa Inggris lain.",
            }

        q_vec = np.mean([self.blocks_embeddings[self.blocks_vocab_map[t]] for t in known_tokens], axis=0)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return {
                "clue": clue,
                "matched": False,
                "best_word": None,
                "best_score": 0.0,
                "rankings": [],
                "message": "Kata tersebut belum menghasilkan vektor yang valid.",
            }
        q_vec = q_vec / q_norm

        b_indices = np.array([self.blocks_vocab_map[w] for w in unique_board], dtype=np.int64)
        b_vecs = self.blocks_embeddings[b_indices]
        sims = b_vecs @ q_vec

        order = np.argsort(sims)[::-1]
        rankings = [
            {"word": unique_board[int(i)], "similarity": round(float(sims[int(i)]), 4)}
            for i in order
        ]
        return {
            "clue": clue,
            "matched": True,
            "best_word": rankings[0]["word"],
            "best_score": rankings[0]["similarity"],
            "used_tokens": known_tokens,
            "rankings": rankings[:6],
            "message": f"Cocok terbaik dengan kata {rankings[0]['word'].capitalize()} ({rankings[0]['similarity']:.3f}).",
        }

    def _load_recommender(self):
        rec_path = self.models_dir / "game_recommender.joblib"
        if not rec_path.exists():
            self.recommender_error = "Indeks rekomendasi game belum tersedia di folder models."
            return
        try:
            import joblib

            self.recommender = joblib.load(rec_path)
        except Exception as exc:
            self.recommender_error = f"Gagal memuat indeks rekomendasi game: {exc}"

    def get_catalog(self, limit: int = 12) -> dict:
        if self.recommender is None:
            return {
                "total_indexed_games": 0,
                "games": [],
            }
        games = self.recommender["games"]
        sorted_games = sorted(
            games,
            key=lambda g: (g["positive_rate"], g["positive_reviews"]),
            reverse=True,
        )[: max(1, min(int(limit), len(games)))]

        items = [
            {
                "app_id": g["app_id"],
                "app_name": g["app_name"],
                "image_url": f"/static/images/games/{g['app_id']}.jpg",
                "fallback_image_url": f"https://cdn.cloudflare.steamstatic.com/steam/apps/{g['app_id']}/header.jpg",
                "store_url": f"https://store.steampowered.com/app/{g['app_id']}/",
                "positive_rate": g["positive_rate"],
                "total_reviews": g["total_reviews"],
                "positive_reviews": g["positive_reviews"],
            }
            for g in sorted_games
        ]
        return {
            "total_indexed_games": len(games),
            "games": items,
        }

    def recommend_games(self, query: str, top_k: int = 8) -> dict:
        if self.recommender is None:
            raise RuntimeError(self.recommender_error or "Indeks rekomendasi game tidak tersedia.")

        from sklearn.metrics.pairwise import cosine_similarity

        cleaned_query = clean_for_lstm(clean_for_transformer(query))
        if not cleaned_query:
            raise ValueError("Kata kunci pencarian tidak valid.")

        vec = self.recommender["vectorizer"]
        game_matrix = self.recommender["game_matrix"]
        games = self.recommender["games"]
        sample_texts = self.recommender["sample_texts"]
        sample_game_idx = self.recommender["sample_game_idx"]
        sample_matrix = self.recommender["sample_matrix"]

        q_vec = vec.transform([cleaned_query])
        if q_vec.nnz > 0:
            game_sims = cosine_similarity(q_vec, game_matrix).ravel()
            sample_sims = cosine_similarity(q_vec, sample_matrix).ravel()
        else:
            game_sims = np.zeros(len(games), dtype=np.float32)
            sample_sims = np.zeros(len(sample_texts), dtype=np.float32)

        ignore_title_tokens = {"the", "of", "and", "for", "with", "in", "on", "to", "a", "an", "game", "games"}
        q_tokens = [tok for tok in cleaned_query.split() if len(tok) >= 2 and tok not in ignore_title_tokens]
        q_token_set = set(q_tokens)
        q_phrase = " ".join(cleaned_query.split())

        title_bonuses = np.zeros(len(games), dtype=np.float32)
        for i, info in enumerate(games):
            norm_title = " ".join(clean_for_lstm(clean_for_transformer(info["app_name"])).split())
            if not norm_title:
                continue
            if len(q_phrase) >= 3 and re.search(rf"\b{re.escape(q_phrase)}\b", norm_title):
                title_bonuses[i] = 0.45
            elif q_token_set and len(q_tokens) <= 4:
                t_tokens = {tok for tok in norm_title.split() if len(tok) >= 2 and tok not in ignore_title_tokens}
                if t_tokens:
                    overlap = len(q_token_set & t_tokens) / len(q_token_set)
                    if overlap >= 0.5:
                        title_bonuses[i] = 0.22 * overlap

        combined_scores = game_sims + title_bonuses

        if float(combined_scores.max()) <= 0.0:
            return {
                "query": query,
                "total_indexed_games": len(games),
                "matched": False,
                "message": "Kata kunci belum cocok dengan judul maupun kosakata ulasan. Coba gunakan kata kunci bahasa Inggris lain.",
                "recommendations": [],
            }

        limit = max(1, min(int(top_k), 12, len(games)))
        ranked_indices = np.argsort(combined_scores)[::-1][:limit]

        results = []
        for idx in ranked_indices:
            score = float(combined_scores[idx])
            if score <= 0.0:
                continue
            info = games[int(idx)]
            mask = np.where(sample_game_idx == int(idx))[0]
            if len(mask) > 0:
                best_sample_order = mask[np.argsort(sample_sims[mask])[::-1][:2]]
                snippets = [
                    {
                        "text": sample_texts[int(s_idx)],
                        "similarity": round(float(sample_sims[int(s_idx)]), 4),
                    }
                    for s_idx in best_sample_order
                ]
            else:
                snippets = []

            results.append(
                {
                    "app_id": info["app_id"],
                    "app_name": info["app_name"],
                    "image_url": f"/static/images/games/{info['app_id']}.jpg",
                    "fallback_image_url": f"https://cdn.cloudflare.steamstatic.com/steam/apps/{info['app_id']}/header.jpg",
                    "store_url": f"https://store.steampowered.com/app/{info['app_id']}/",
                    "similarity": round(score, 4),
                    "positive_rate": info["positive_rate"],
                    "total_reviews": info["total_reviews"],
                    "positive_reviews": info["positive_reviews"],
                    "sample_reviews": snippets,
                }
            )

        return {
            "query": query,
            "total_indexed_games": len(games),
            "matched": len(results) > 0,
            "message": "" if results else "Belum ditemukan game yang cocok dengan kata kunci tersebut.",
            "recommendations": results,
        }

    def _extract_blocked_words(self, app_name: str) -> list[str]:
        ignore = {
            "the", "and", "for", "with", "from", "into", "that", "this",
            "edition", "game", "games", "part", "online", "wild", "definitive",
            "remastered", "special", "complete", "enhanced", "ultimate",
        }
        tokens = re.findall(r"[a-z0-9]+", app_name.lower())
        blocked = sorted({tok for tok in tokens if len(tok) >= 3 and tok not in ignore})
        return blocked

    def get_game_round(self, count: int = 6, exclude_target_ids: list[str] | None = None) -> dict:
        if self.recommender is None:
            raise RuntimeError(self.recommender_error or "Indeks rekomendasi game tidak tersedia.")

        games = self.recommender["games"]
        eligible_indices = [i for i, g in enumerate(games) if g["positive_reviews"] >= 100]
        if len(eligible_indices) < count:
            eligible_indices = list(range(len(games)))

        n_pick = max(3, min(int(count), 6, len(eligible_indices)))
        rng = np.random.default_rng()
        chosen_indices = rng.choice(eligible_indices, size=n_pick, replace=False).tolist()

        excluded = set(exclude_target_ids or [])
        target_pool = [i for i in chosen_indices if games[i]["app_id"] not in excluded]
        if not target_pool:
            target_pool = chosen_indices
        target_idx = int(rng.choice(target_pool))
        target_game = games[target_idx]

        items = []
        for idx in chosen_indices:
            g = games[int(idx)]
            items.append(
                {
                    "app_id": g["app_id"],
                    "app_name": g["app_name"],
                    "image_url": f"/static/images/games/{g['app_id']}.jpg",
                    "fallback_image_url": f"https://cdn.cloudflare.steamstatic.com/steam/apps/{g['app_id']}/header.jpg",
                    "positive_rate": g["positive_rate"],
                    "positive_reviews": g["positive_reviews"],
                    "is_target": g["app_id"] == target_game["app_id"],
                }
            )

        return {
            "target_app_id": target_game["app_id"],
            "target_app_name": target_game["app_name"],
            "blocked_words": self._extract_blocked_words(target_game["app_name"]),
            "games": items,
        }

    def score_semantris_clue(self, clue: str, candidate_ids: list[str], target_app_id: str) -> dict:
        if self.recommender is None:
            raise RuntimeError(self.recommender_error or "Indeks rekomendasi game tidak tersedia.")

        from sklearn.metrics.pairwise import cosine_similarity

        raw_clue = str(clue).strip()
        cleaned_clue = clean_for_lstm(clean_for_transformer(raw_clue))
        words = cleaned_clue.split()

        if not words:
            raise ValueError("Petunjuk tidak boleh kosong.")
        if len(words) > 6:
            raise ValueError("Gunakan maksimal 6 kata petunjuk agar seperti permainan asosiasi kata.")

        games = self.recommender["games"]
        id_to_idx = {g["app_id"]: i for i, g in enumerate(games)}

        valid_indices = []
        seen = set()
        for cid in candidate_ids:
            key = str(cid)
            if key in id_to_idx and key not in seen:
                valid_indices.append(id_to_idx[key])
                seen.add(key)

        target_key = str(target_app_id)
        if target_key not in id_to_idx or target_key not in seen:
            raise ValueError("Daftar game pada ronde ini tidak valid. Mulai ronde baru.")
        if len(valid_indices) < 2:
            raise ValueError("Minimal 2 game kandidat diperlukan untuk penilaian.")

        target_game = games[id_to_idx[target_key]]
        blocked = self._extract_blocked_words(target_game["app_name"])
        clue_tokens = set(re.findall(r"[a-z0-9]+", raw_clue.lower()))
        used_blocked = [w for w in blocked if w in clue_tokens]
        if used_blocked:
            joined = ", ".join(used_blocked)
            raise ValueError(f"Jangan memakai kata dari judul target ({joined}). Coba deskripsikan gameplay atau temanya.")

        vec = self.recommender["vectorizer"]
        game_matrix = self.recommender["game_matrix"]
        sample_texts = self.recommender["sample_texts"]
        sample_game_idx = self.recommender["sample_game_idx"]
        sample_matrix = self.recommender["sample_matrix"]

        q_vec = vec.transform([cleaned_clue])
        if q_vec.nnz == 0:
            return {
                "clue": raw_clue,
                "matched": False,
                "hit": False,
                "target_rank": None,
                "points": 0,
                "message": "Kata tersebut belum dikenali di kosakata ulasan Steam. Coba kata bahasa Inggris yang lebih umum.",
                "rankings": [],
            }

        sub_matrix = game_matrix[valid_indices]
        sims = cosine_similarity(q_vec, sub_matrix).ravel()
        sample_sims = cosine_similarity(q_vec, sample_matrix).ravel()

        order = np.argsort(sims)[::-1]
        rankings = []
        target_rank = len(valid_indices)
        top_snippet = None
        target_snippet = None

        def best_snippet_for(global_idx: int):
            mask = np.where(sample_game_idx == int(global_idx))[0]
            if len(mask) == 0:
                return None
            best_s = int(mask[np.argmax(sample_sims[mask])])
            return {
                "text": sample_texts[best_s],
                "similarity": round(float(sample_sims[best_s]), 4),
            }

        for rank_pos, local_pos in enumerate(order, start=1):
            g_idx = int(valid_indices[int(local_pos)])
            g_info = games[g_idx]
            sim_val = float(sims[int(local_pos)])
            is_tgt = g_info["app_id"] == target_key
            if is_tgt:
                target_rank = rank_pos
                target_snippet = best_snippet_for(g_idx)
            if rank_pos == 1:
                top_snippet = best_snippet_for(g_idx)
            rankings.append(
                {
                    "rank": rank_pos,
                    "app_id": g_info["app_id"],
                    "app_name": g_info["app_name"],
                    "similarity": round(sim_val, 4),
                    "is_target": is_tgt,
                }
            )

        top_score = rankings[0]["similarity"]
        second_score = rankings[1]["similarity"] if len(rankings) > 1 else 0.0
        hit = target_rank == 1 and top_score > 0.0

        points = 0
        if hit:
            margin_bonus = int(min(40, round((top_score - second_score) * 400)))
            concise_bonus = 20 if len(words) <= 2 else (10 if len(words) <= 4 else 0)
            points = 100 + margin_bonus + concise_bonus
            message = f"Tepat sasaran. AI menempatkan {target_game['app_name']} di peringkat 1."
        elif top_score <= 0.0:
            message = "Kata tersebut belum memiliki bobot kemiripan pada keenam game ini. Coba kata lain."
        else:
            winner_name = rankings[0]["app_name"]
            message = (
                f"Belum tepat. AI justru memilih {winner_name} di peringkat 1, "
                f"sedangkan target berada di peringkat {target_rank}."
            )

        return {
            "clue": raw_clue,
            "matched": top_score > 0.0,
            "hit": hit,
            "target_rank": target_rank,
            "points": points,
            "message": message,
            "rankings": rankings,
            "top_game_name": rankings[0]["app_name"],
            "top_review_snippet": top_snippet,
            "target_review_snippet": target_snippet,
        }

    def _get_explainer(self):
        if self._explainer is None:
            from lime.lime_text import LimeTextExplainer

            self._explainer = LimeTextExplainer(
                class_names=["Tidak Direkomendasikan", "Direkomendasikan"],
                split_expression=r"\W+",
                bow=True,
                random_state=42,
            )
        return self._explainer

    def _encode_lstm_batch(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = int(self.lstm_config["max_len"])
        pad_idx = int(self.lstm_config["pad_idx"])
        unk_idx = int(self.lstm_config["unk_idx"])
        n = len(texts)
        arr = np.full((n, max_len), pad_idx, dtype=np.int64)
        lengths = np.zeros(n, dtype=np.int64)
        get_id = self.lstm_vocab.get

        for i, raw in enumerate(texts):
            cleaned = clean_for_lstm(clean_for_transformer(raw))
            tokens = cleaned.split()[:max_len]
            lengths[i] = max(len(tokens), 1)
            for j, tok in enumerate(tokens):
                arr[i, j] = get_id(tok, unk_idx)

        return torch.from_numpy(arr).to(self.device), torch.from_numpy(lengths).to(self.device)

    @torch.no_grad()
    def predict_lstm_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.lstm_model is None:
            raise RuntimeError(self.lstm_error or "Model LSTM tidak tersedia.")
        probs = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            x_b, len_b = self._encode_lstm_batch(batch_texts)
            logits = self.lstm_model(x_b, len_b)
            p_pos = torch.sigmoid(logits).cpu().numpy()
            p_neg = 1.0 - p_pos
            probs.append(np.column_stack([p_neg, p_pos]))
        return np.vstack(probs)

    @torch.no_grad()
    def predict_distilbert_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if self.distilbert_model is None or self.distilbert_tokenizer is None:
            raise RuntimeError(self.distilbert_error or "Model DistilBERT tidak tersedia.")
        max_len = int(os.environ.get("DISTILBERT_MAX_LEN", "256"))
        probs = []
        for start in range(0, len(texts), batch_size):
            batch_texts = [clean_for_transformer(t) for t in texts[start : start + batch_size]]
            encoded = self.distilbert_tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.distilbert_model(**encoded)
            batch_probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            probs.append(batch_probs)
        return np.vstack(probs)

    def _format_prediction(self, model_name: str, probs_row: np.ndarray, extra: dict | None = None) -> dict:
        prob_neg = float(probs_row[0])
        prob_pos = float(probs_row[1])
        is_recommended = prob_pos >= prob_neg
        payload = {
            "available": True,
            "model_name": model_name,
            "prediction": 1 if is_recommended else 0,
            "label": "Direkomendasikan" if is_recommended else "Tidak Direkomendasikan",
            "prob_not_recommended": round(prob_neg, 4),
            "prob_recommended": round(prob_pos, 4),
            "confidence": round(max(prob_neg, prob_pos), 4),
        }
        if extra:
            payload.update(extra)
        return payload

    def explain_with_lime(self, text: str, lime_model: str = "lstm", num_features: int = 12, num_samples: int = 240) -> dict:
        chosen = lime_model.lower().strip()
        if chosen == "distilbert" and self.distilbert_model is not None:
            predict_fn = lambda items: self.predict_distilbert_proba(items, batch_size=16)
            used_model = "DistilBERT"
            used_key = "distilbert"
            samples = min(num_samples, 120)
        elif self.lstm_model is not None:
            predict_fn = lambda items: self.predict_lstm_proba(items, batch_size=64)
            used_model = self.lstm_config.get("experiment_name", "BiLSTM_Tuned") if self.lstm_config else "LSTM"
            used_key = "lstm"
            samples = num_samples
        else:
            return {
                "available": False,
                "message": "Tidak ada model aktif untuk menghasilkan penjelasan LIME.",
                "weights": [],
            }

        explainer = self._get_explainer()
        explanation = explainer.explain_instance(
            text_instance=clean_for_transformer(text),
            classifier_fn=predict_fn,
            labels=(1,),
            num_features=num_features,
            num_samples=samples,
        )
        pairs = explanation.as_list(label=1)
        weights = [
            {
                "word": word,
                "weight": round(float(weight), 4),
                "direction": "positive" if weight >= 0 else "negative",
            }
            for word, weight in pairs
        ]
        return {
            "available": True,
            "source_key": used_key,
            "source_model": used_model,
            "num_samples": samples,
            "weights": weights,
        }

    def get_health(self) -> dict:
        return {
            "status": "ok",
            "device": str(self.device),
            "models": {
                "lstm": {
                    "loaded": self.lstm_model is not None,
                    "name": self.lstm_config.get("experiment_name", "LSTM") if self.lstm_config else "LSTM",
                    "metrics": self.lstm_config.get("test_metrics") if self.lstm_config else None,
                    "error": self.lstm_error,
                },
                "distilbert": {
                    "loaded": self.distilbert_model is not None,
                    "name": "DistilBERT",
                    "source": self.distilbert_source,
                    "error": self.distilbert_error,
                },
                "recommender": {
                    "loaded": self.recommender is not None,
                    "games": len(self.recommender["games"]) if self.recommender is not None else 0,
                    "error": self.recommender_error,
                },
                "blocks": {
                    "loaded": self.blocks_data is not None,
                    "words": len(self.blocks_data["board_pool"]) if self.blocks_data is not None else 0,
                    "error": self.blocks_error,
                },
                "game_stats": {
                    "loaded": self.game_stats is not None,
                    "games": self.game_stats["total_games"] if self.game_stats is not None else 0,
                    "error": self.game_stats_error,
                },
            },
        }

    def predict(self, text: str, lime_model: str = "lstm") -> dict:
        cleaned = clean_for_transformer(text)
        result = {
            "cleaned_text": cleaned,
            "lstm": None,
            "distilbert": None,
            "lime": None,
        }

        if self.lstm_model is not None:
            lstm_probs = self.predict_lstm_proba([cleaned])[0]
            result["lstm"] = self._format_prediction(
                self.lstm_config.get("experiment_name", "BiLSTM_Tuned"),
                lstm_probs,
            )
        else:
            result["lstm"] = {
                "available": False,
                "model_name": "LSTM",
                "message": self.lstm_error or "Model LSTM tidak tersedia.",
            }

        if self.distilbert_model is not None:
            db_probs = self.predict_distilbert_proba([cleaned])[0]
            result["distilbert"] = self._format_prediction(
                "DistilBERT",
                db_probs,
                extra={"source": self.distilbert_source},
            )
        else:
            result["distilbert"] = {
                "available": False,
                "model_name": "DistilBERT",
                "message": self.distilbert_error or "Model DistilBERT tidak tersedia.",
            }

        result["lime"] = self.explain_with_lime(cleaned, lime_model=lime_model)
        return result
