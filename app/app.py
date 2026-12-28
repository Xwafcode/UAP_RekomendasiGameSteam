import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from model_service import SentimentModelService

APP_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(response):
    if response.content_type and ("text/html" in response.content_type or "javascript" in response.content_type or "text/css" in response.content_type):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

service = SentimentModelService(root_dir=APP_DIR.parent)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(service.get_health())


@app.route("/api/games", methods=["GET"])
def games_catalog():
    raw_limit = request.args.get("limit", "12")
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        limit = 12
    return jsonify(service.get_catalog(limit=limit))


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    review_text = str(payload.get("review", "")).strip()
    lime_model = str(payload.get("lime_model", "lstm")).strip().lower()

    if not review_text:
        return jsonify({"error": "Teks ulasan tidak boleh kosong."}), 400

    if len(review_text.split()) < 3:
        return jsonify({"error": "Masukkan ulasan minimal 3 kata agar analisis lebih bermakna."}), 400

    if len(review_text) > 5000:
        return jsonify({"error": "Panjang ulasan maksimal 5.000 karakter."}), 400

    try:
        prediction = service.predict(review_text, lime_model=lime_model)
        return jsonify(prediction)
    except Exception as exc:
        return jsonify({"error": f"Terjadi kesalahan saat memproses prediksi: {exc}"}), 500


@app.route("/api/recommend", methods=["POST"])
def recommend():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    top_k = payload.get("top_k", 5)

    if not query:
        return jsonify({"error": "Kata kunci atau deskripsi game tidak boleh kosong."}), 400

    if len(query) > 1000:
        return jsonify({"error": "Panjang pencarian maksimal 1.000 karakter."}), 400

    try:
        top_k_int = int(top_k)
    except (TypeError, ValueError):
        top_k_int = 5

    try:
        data = service.recommend_games(query, top_k=top_k_int)
        return jsonify(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Terjadi kesalahan saat mencari rekomendasi game: {exc}"}), 500


@app.route("/api/game/round", methods=["GET"])
def game_round():
    raw_count = request.args.get("count", "6")
    raw_exclude = request.args.get("exclude", "")
    exclude_ids = [item.strip() for item in raw_exclude.split(",") if item.strip()]
    try:
        count = int(raw_count)
    except (TypeError, ValueError):
        count = 6

    try:
        return jsonify(service.get_game_round(count=count, exclude_target_ids=exclude_ids))
    except Exception as exc:
        return jsonify({"error": f"Gagal menyiapkan ronde permainan: {exc}"}), 500


@app.route("/api/game/score", methods=["POST"])
def game_score():
    payload = request.get_json(silent=True) or {}
    clue = str(payload.get("clue", "")).strip()
    candidate_ids = payload.get("candidate_ids", [])
    target_app_id = str(payload.get("target_app_id", "")).strip()

    if not isinstance(candidate_ids, list) or not target_app_id:
        return jsonify({"error": "Data ronde permainan tidak lengkap."}), 400

    try:
        result = service.score_semantris_clue(clue, candidate_ids, target_app_id)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Gagal menilai petunjuk: {exc}"}), 500


@app.route("/api/blocks/words", methods=["GET"])
def blocks_words():
    try:
        return jsonify(service.get_blocks_words())
    except Exception as exc:
        return jsonify({"error": f"Gagal memuat daftar kata permainan: {exc}"}), 500


@app.route("/api/blocks/rank", methods=["POST"])
def blocks_rank():
    payload = request.get_json(silent=True) or {}
    clue = str(payload.get("clue", "")).strip()
    board_words = payload.get("board_words", [])
    if not isinstance(board_words, list):
        return jsonify({"error": "Daftar kata pada papan tidak valid."}), 400
    try:
        return jsonify(service.rank_blocks_words(clue, board_words))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Gagal memeringkat kata pada papan: {exc}"}), 500


@app.route("/api/stats/games", methods=["GET"])
def stats_games_list():
    try:
        return jsonify(service.get_stats_games_list())
    except Exception as exc:
        return jsonify({"error": f"Gagal memuat daftar game: {exc}"}), 500


@app.route("/api/stats/game/<app_id>", methods=["GET"])
def stats_single_game(app_id):
    sentiment = request.args.get("sentiment", "all")
    query = request.args.get("q", "")
    try:
        return jsonify(service.get_single_game_stats(app_id, sentiment=sentiment, query=query))
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Gagal memuat statistik game: {exc}"}), 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
