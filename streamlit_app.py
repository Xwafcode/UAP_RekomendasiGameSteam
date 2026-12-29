import base64
import html
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parent
APP_DIR = ROOT_DIR / "app"
IMG_DIR = APP_DIR / "static" / "images" / "games"
MODELS_DIR = ROOT_DIR / "models"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_service import SentimentModelService

DEFAULT_DISTILBERT_ID = "theworldisugly/steam-review-distilbert"
GAME_COLS = 10
GAME_ROWS = 10
GAME_COLORS = ["red", "blue", "green", "purple"]

st.set_page_config(
    page_title="Steam Review AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cabin:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');

        :root {
            --steam-topbar: #171d25;
            --steam-bg: #1b2838;
            --steam-card: #121c27;
            --steam-border: #2a475e;
            --steam-text: #c7d5e0;
            --steam-bright: #ffffff;
            --steam-muted: #8f98a0;
            --steam-blue: #1a9fff;
            --steam-sky: #66c0f4;
            --steam-green-bg: #4c6b22;
            --steam-green-bright: #beee11;
            --steam-red: #e05a47;
        }

        html, body, [class*="css"], .stApp {
            font-family: "Motiva Sans", "Cabin", Arial, Helvetica, sans-serif !important;
            color: var(--steam-text);
        }

        .stApp {
            background-color: #1b2838;
            background-image:
                radial-gradient(ellipse 110% 420px at 50% 0%, rgba(42, 71, 94, 0.55), transparent 72%),
                linear-gradient(180deg, #1b2838 0%, #141e2b 58%, #0f1620 100%);
            background-attachment: fixed;
        }

        header[data-testid="stHeader"],
        footer,
        #MainMenu,
        [data-testid="stToolbar"] {
            display: none !important;
        }

        .block-container {
            max-width: 1240px !important;
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
        }

        .steam-brand-bar {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            background: #171d25;
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 4px;
            padding: 0.72rem 1.1rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
        }

        .steam-brand-title {
            font-size: 1.06rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            color: #ffffff;
        }

        .steam-nav-wrap {
            margin-bottom: 1rem;
            border-bottom: 1px solid rgba(102, 192, 244, 0.18);
            padding-bottom: 0.35rem;
        }

        .steam-nav-wrap .stButton button {
            background: transparent !important;
            color: #dcdedf !important;
            border: none !important;
            border-bottom: 3px solid transparent !important;
            border-radius: 0 !important;
            font-weight: 500 !important;
            font-size: 0.92rem !important;
            letter-spacing: 0.05em !important;
            padding: 0.45rem 0.6rem !important;
            box-shadow: none !important;
        }

        .steam-nav-wrap .stButton button:hover {
            color: #ffffff !important;
        }

        .steam-nav-wrap .stButton button[kind="primary"] {
            background: transparent !important;
            color: #1a9fff !important;
            border-bottom: 3px solid #1a9fff !important;
            font-weight: 600 !important;
        }

        h1.steam-h1 {
            margin: 0.15rem 0 0.7rem;
            font-size: 1.8rem;
            font-weight: 400;
            color: #ffffff;
            letter-spacing: 0.01em;
        }

        h2.steam-h2 {
            margin: 1rem 0 0.65rem;
            font-size: 1.12rem;
            font-weight: 500;
            color: #ffffff;
            letter-spacing: 0.02em;
        }

        .steam-subtitle {
            margin: 0 0 0.95rem;
            font-size: 0.92rem;
            color: #8f98a0;
        }

        .steam-panel {
            background: rgba(16, 24, 34, 0.92);
            border: 1px solid rgba(102, 192, 244, 0.18);
            border-radius: 4px;
            padding: 1.2rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
            margin-bottom: 1rem;
        }

        .stTextArea textarea {
            background: #0d141d !important;
            color: #ffffff !important;
            border: 1px solid #2a475e !important;
            border-radius: 3px !important;
            font-family: "Motiva Sans", "Cabin", Arial, sans-serif !important;
        }

        .stTextInput input {
            background: #3a4c5e !important;
            color: #ffffff !important;
            border: 1px solid rgba(0, 0, 0, 0.35) !important;
            border-radius: 3px !important;
            font-family: "Motiva Sans", "Cabin", Arial, sans-serif !important;
        }

        .stTextInput input::placeholder {
            color: #c2cfd8 !important;
            font-style: italic !important;
        }

        .stSelectbox [data-baseweb="select"] > div {
            background: #233346 !important;
            color: #ffffff !important;
            border: 1px solid #2a475e !important;
            border-radius: 3px !important;
        }

        .stButton button[kind="primary"],
        .stFormSubmitButton button[kind="primary"] {
            background: linear-gradient(90deg, #06bfff 0%, #2d73ff 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 3px !important;
            font-weight: 700 !important;
        }

        .stButton button[kind="secondary"] {
            background: #1c2c3e !important;
            color: #66c0f4 !important;
            border: 1px solid #2a475e !important;
            border-radius: 3px !important;
            font-size: 0.84rem !important;
        }

        .model-tag {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #66c0f4;
        }

        .verdict-badge {
            display: inline-block;
            padding: 0.32rem 0.78rem;
            border-radius: 3px;
            font-size: 0.86rem;
            font-weight: 700;
            margin: 0.55rem 0 0.85rem;
        }

        .verdict-pos {
            background: rgba(76, 107, 34, 0.35);
            border: 1px solid rgba(163, 207, 6, 0.5);
            color: #beee11;
        }

        .verdict-neg {
            background: rgba(201, 74, 61, 0.22);
            border: 1px solid rgba(224, 90, 71, 0.55);
            color: #ff9f93;
        }

        .prob-row {
            margin-bottom: 0.65rem;
        }

        .prob-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            margin-bottom: 0.22rem;
        }

        .prob-track {
            height: 8px;
            border-radius: 2px;
            background: #233142;
            overflow: hidden;
        }

        .prob-fill-pos {
            height: 100%;
            background: linear-gradient(90deg, #588a1b 0%, #a3cf06 100%);
        }

        .prob-fill-neg {
            height: 100%;
            background: linear-gradient(90deg, #a63226 0%, #e05a47 100%);
        }

        .unavailable-box {
            padding: 0.85rem;
            border-radius: 3px;
            background: rgba(180, 118, 22, 0.16);
            border: 1px solid rgba(245, 195, 107, 0.35);
            color: #f5c36b;
            font-size: 0.88rem;
        }

        .highlighted-review {
            padding: 0.95rem 1.05rem;
            border-radius: 3px;
            background: #0d141d;
            border: 1px solid #2a475e;
            font-size: 0.96rem;
            line-height: 1.9;
            color: #ffffff;
            white-space: pre-wrap;
            word-wrap: break-word;
            margin-top: 0.6rem;
        }

        mark.lime-token {
            padding: 0.08rem 0.25rem;
            border-radius: 2px;
            color: #ffffff;
            font-weight: 600;
        }

        .weights-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(185px, 1fr));
            gap: 0.45rem;
            margin-top: 0.65rem;
        }

        .weight-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.38rem 0.65rem;
            border-radius: 3px;
            background: #172330;
            border: 1px solid rgba(255, 255, 255, 0.07);
            font-size: 0.83rem;
        }

        .weight-pos { color: #beee11; font-weight: 700; }
        .weight-neg { color: #ff9f93; font-weight: 700; }

        .steam-tile {
            background: #121c27;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 2px;
            overflow: hidden;
            margin-bottom: 0.95rem;
            box-shadow: 0 3px 12px rgba(0, 0, 0, 0.42);
        }

        .steam-tile-media {
            position: relative;
            width: 100%;
            aspect-ratio: 460 / 215;
            background: #0a1017;
            overflow: hidden;
        }

        .steam-tile-media img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .steam-badge-bar {
            position: absolute;
            right: 8px;
            bottom: 8px;
            display: flex;
            border-radius: 2px;
            overflow: hidden;
            font-size: 0.74rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.65);
        }

        .steam-badge-accent {
            background: #4c6b22;
            color: #beee11;
            font-weight: 800;
            padding: 0.28rem 0.45rem;
        }

        .steam-badge-dark {
            background: rgba(20, 29, 39, 0.94);
            color: #ffffff;
            padding: 0.28rem 0.5rem;
            font-weight: 600;
        }

        .steam-tile-body {
            padding: 0.7rem 0.8rem 0.8rem;
        }

        .steam-tile-title {
            margin: 0 0 0.3rem;
            font-size: 0.94rem;
            font-weight: 700;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .steam-tile-title a {
            color: #ffffff;
            text-decoration: none;
        }

        .steam-tile-title a:hover {
            color: #66c0f4;
        }

        .steam-tile-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: #8f98a0;
            margin-bottom: 0.45rem;
        }

        .snippet-box {
            margin: 0.45rem 0 0.2rem;
            padding: 0.45rem 0.6rem;
            background: #0d151e;
            border-left: 2px solid #66c0f4;
            font-size: 0.78rem;
            color: #c7d5e0;
            line-height: 1.4;
        }

        .hud-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.95rem;
        }

        .hud-stat {
            background: rgba(16, 24, 34, 0.92);
            border: 1px solid rgba(102, 192, 244, 0.18);
            border-radius: 3px;
            padding: 0.7rem 0.9rem;
        }

        .hud-label {
            display: block;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #8f98a0;
        }

        .hud-value {
            font-size: 1.35rem;
            color: #ffffff;
            font-weight: 700;
        }

        .ratio-bar {
            height: 22px;
            border-radius: 3px;
            overflow: hidden;
            background: #233142;
            display: flex;
            margin: 0.5rem 0;
        }

        .kw-chip-list {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.5rem;
        }

        .kw-chip {
            padding: 0.26rem 0.6rem;
            border-radius: 3px;
            font-size: 0.8rem;
            font-weight: 600;
        }

        .kw-pos {
            background: rgba(76, 107, 34, 0.35);
            border: 1px solid rgba(163, 207, 6, 0.5);
            color: #beee11;
        }

        .kw-neg {
            background: rgba(201, 74, 61, 0.22);
            border: 1px solid rgba(224, 90, 71, 0.55);
            color: #ffb4a9;
        }

        .rev-card {
            background: #0d151e;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 3px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.75rem;
        }

        .rev-pos { border-left: 3px solid #a3cf06; }
        .rev-neg { border-left: 3px solid #e05a47; }

        .stats-hero {
            display: grid;
            grid-template-columns: 220px minmax(0, 1fr);
            gap: 1.1rem;
            align-items: center;
        }

        .stats-hero img {
            width: 220px;
            aspect-ratio: 460 / 215;
            object-fit: cover;
            border-radius: 3px;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }

        @media (max-width: 768px) {
            .hud-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .stats-hero { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_secret_or_env(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def ensure_lstm_weights():
    target = MODELS_DIR / "lstm_best.pt"
    if target.exists() and target.stat().st_size > 1_000_000:
        return
    lstm_url = get_secret_or_env("LSTM_MODEL_URL", "")
    if lstm_url:
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(lstm_url, str(target))
        except Exception:
            pass


@st.cache_resource(show_spinner="Memuat model...")
def load_service() -> SentimentModelService:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ensure_lstm_weights()
    local_db = MODELS_DIR / "distilbert_best"
    if not os.environ.get("DISTILBERT_MODEL_ID") and not (local_db / "config.json").exists():
        os.environ["DISTILBERT_MODEL_ID"] = get_secret_or_env("DISTILBERT_MODEL_ID", DEFAULT_DISTILBERT_ID)
    return SentimentModelService(root_dir=ROOT_DIR)


@st.cache_data(show_spinner=False)
def get_game_image_src(app_id: str) -> str:
    fp = IMG_DIR / f"{app_id}.jpg"
    if fp.exists():
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{app_id}/header.jpg"


def render_model_card(payload: dict, fallback_name: str):
    name = html.escape(payload.get("model_name") or fallback_name)
    tag = "Model Pembanding" if "LSTM" in name else "Model Transformer"
    if not payload.get("available"):
        msg = html.escape(payload.get("message") or "Model belum tersedia.")
        st.markdown(
            f'<div class="steam-panel"><div class="model-tag">{tag}</div>'
            f'<h3 style="margin:0.2rem 0 0.7rem;color:#fff;">{name}</h3>'
            f'<div class="unavailable-box">{msg}</div></div>',
            unsafe_allow_html=True,
        )
        return
    is_pos = payload["prediction"] == 1
    badge_cls = "verdict-pos" if is_pos else "verdict-neg"
    p_pos = payload["prob_recommended"] * 100
    p_neg = payload["prob_not_recommended"] * 100
    label = html.escape(payload["label"])
    st.markdown(
        f"""
        <div class="steam-panel">
            <div class="model-tag">{tag}</div>
            <h3 style="margin:0.2rem 0 0.1rem;color:#fff;">{name}</h3>
            <span class="verdict-badge {badge_cls}">{label}</span>
            <div class="prob-row">
                <div class="prob-label"><span>Direkomendasikan</span><strong>{p_pos:.2f}%</strong></div>
                <div class="prob-track"><div class="prob-fill-pos" style="width:{p_pos:.2f}%;"></div></div>
            </div>
            <div class="prob-row">
                <div class="prob-label"><span>Tidak Direkomendasikan</span><strong>{p_neg:.2f}%</strong></div>
                <div class="prob-track"><div class="prob-fill-neg" style="width:{p_neg:.2f}%;"></div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_lime_panel(text: str, lime_payload: dict):
    if not lime_payload or not lime_payload.get("available"):
        msg = html.escape((lime_payload or {}).get("message") or "Penjelasan LIME tidak tersedia.")
        st.markdown(f'<div class="steam-panel"><div class="unavailable-box">{msg}</div></div>', unsafe_allow_html=True)
        return
    weight_map = {}
    max_abs = 0.0
    for entry in lime_payload["weights"]:
        key = entry["word"].lower()
        weight_map[key] = entry["weight"]
        max_abs = max(max_abs, abs(entry["weight"]))

    parts = re.split(r"(\W+)", text)
    rendered = []
    for part in parts:
        if not part:
            continue
        low = part.lower()
        if re.match(r"^\w+$", part) and low in weight_map and max_abs > 0:
            w = weight_map[low]
            ratio = min(1.0, abs(w) / max_abs)
            alpha = 0.24 + ratio * 0.42
            color = f"rgba(163, 207, 6, {alpha:.2f})" if w >= 0 else f"rgba(224, 90, 71, {alpha:.2f})"
            rendered.append(
                f'<mark class="lime-token" style="background:{color};" title="Bobot LIME: {w:+.4f}">{html.escape(part)}</mark>'
            )
        else:
            rendered.append(html.escape(part))

    weight_items = []
    for entry in lime_payload["weights"]:
        cls = "weight-pos" if entry["weight"] >= 0 else "weight-neg"
        weight_items.append(
            f'<div class="weight-item"><span>{html.escape(entry["word"])}</span>'
            f'<span class="{cls}">{entry["weight"]:+.4f}</span></div>'
        )

    st.markdown(
        f"""
        <div class="steam-panel">
            <h2 class="steam-h2" style="margin-top:0;">Sorotan Kata Berbasis LIME</h2>
            <div class="steam-subtitle" style="margin-bottom:0.5rem;">
                Dihasilkan dari model {html.escape(lime_payload['source_model'])} ({lime_payload['num_samples']} sampel perturbasi).
                Hijau mendorong Direkomendasikan, merah mendorong Tidak Direkomendasikan.
            </div>
            <div class="highlighted-review">{"".join(rendered)}</div>
            <div style="margin-top:1rem;font-size:0.88rem;color:#66c0f4;font-weight:600;">Bobot Kontribusi Kata Teratas</div>
            <div class="weights-grid">{"".join(weight_items)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_game_tile(game: dict, badge_text: str, show_snippet: bool = False):
    img_src = get_game_image_src(game["app_id"])
    name = html.escape(game["app_name"])
    store_url = html.escape(game.get("store_url") or f"https://store.steampowered.com/app/{game['app_id']}/")
    pos_pct = game["positive_rate"] * 100
    snip_html = ""
    if show_snippet and game.get("sample_reviews"):
        top = game["sample_reviews"][0]
        snip_html = (
            f'<p class="snippet-box">"{html.escape(top["text"][:160])}"</p>'
            f'<div style="font-size:0.71rem;color:#8f98a0;">Kemiripan cuplikan: {top["similarity"]*100:.1f}%</div>'
        )
    st.markdown(
        f"""
        <div class="steam-tile">
            <a href="{store_url}" target="_blank" rel="noopener noreferrer" style="display:block;">
                <div class="steam-tile-media">
                    <img src="{img_src}" alt="{name}" />
                    <div class="steam-badge-bar">
                        <span class="steam-badge-accent">{html.escape(badge_text)}</span>
                        <span class="steam-badge-dark">{pos_pct:.1f}% Positif</span>
                    </div>
                </div>
            </a>
            <div class="steam-tile-body">
                <h3 class="steam-tile-title"><a href="{store_url}" target="_blank" rel="noopener noreferrer">{name}</a></h3>
                <div class="steam-tile-meta">
                    <span>App ID {html.escape(game['app_id'])}</span>
                    <span>{game['positive_reviews']:,} ulasan +</span>
                </div>
                {snip_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def blocks_build_grid(blocks, exclude_id=None):
    grid = [[None for _ in range(GAME_COLS)] for _ in range(GAME_ROWS)]
    for b in blocks:
        if b["id"] == exclude_id:
            continue
        for dc in range(b["w"]):
            r, c = b["row"], b["col"] + dc
            if 0 <= r < GAME_ROWS and 0 <= c < GAME_COLS:
                grid[r][c] = b["id"]
    return grid


def blocks_can_place(row, col, w, grid):
    if row < 0 or row >= GAME_ROWS or col < 0 or col + w > GAME_COLS:
        return False
    return all(grid[row][col + dc] is None for dc in range(w))


def blocks_settle(blocks):
    moved = True
    while moved:
        moved = False
        for b in sorted(blocks, key=lambda x: -x["row"]):
            grid = blocks_build_grid(blocks, exclude_id=b["id"])
            tr = b["row"]
            while tr + 1 < GAME_ROWS and blocks_can_place(tr + 1, b["col"], b["w"], grid):
                tr += 1
            if tr != b["row"]:
                b["row"] = tr
                moved = True


def blocks_pick_word(blocks, word_pool):
    used = {b["word"] for b in blocks if b["word"]}
    avail = [w for w in word_pool if w not in used]
    return random.choice(avail if avail else word_pool)


def blocks_spawn(blocks, row, label_chance, word_pool, next_id):
    grid = blocks_build_grid(blocks)
    w = random.choice([1, 2, 2, 3])
    cols = [c for c in range(GAME_COLS - w + 1) if blocks_can_place(row, c, w, grid)]
    if not cols and w > 1:
        w = 1
        cols = [c for c in range(GAME_COLS) if blocks_can_place(row, c, 1, grid)]
    if not cols:
        return None, next_id
    col = random.choice(cols)
    word = blocks_pick_word(blocks, word_pool) if random.random() < label_chance and word_pool else None
    blk = {"id": next_id, "row": row, "col": col, "w": w, "color": random.choice(GAME_COLORS), "word": word}
    blocks.append(blk)
    return blk, next_id + 1


def blocks_ensure_words(blocks, word_pool):
    labeled = sum(1 for b in blocks if b["word"])
    unlabeled = [b for b in blocks if not b["word"]]
    random.shuffle(unlabeled)
    while labeled < 10 and unlabeled:
        b = unlabeled.pop()
        b["word"] = blocks_pick_word(blocks, word_pool)
        labeled += 1


def blocks_flood_fill(blocks, start_block):
    grid = blocks_build_grid(blocks)
    id_map = {b["id"]: b for b in blocks}
    visited = {start_block["id"]}
    queue = [start_block]
    while queue:
        curr = queue.pop(0)
        for dc in range(curr["w"]):
            r, c = curr["row"], curr["col"] + dc
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < GAME_ROWS and 0 <= nc < GAME_COLS:
                    nid = grid[nr][nc]
                    if nid is not None and nid not in visited and id_map[nid]["color"] == start_block["color"]:
                        visited.add(nid)
                        queue.append(id_map[nid])
    return visited


def init_blocks_state(word_pool):
    blocks = []
    next_id = 1
    for r in range(GAME_ROWS - 1, GAME_ROWS - 7, -1):
        count = 5 if r == GAME_ROWS - 1 else (4 if r >= GAME_ROWS - 3 else 3)
        for _ in range(count):
            _, next_id = blocks_spawn(blocks, r, 0.56, word_pool, next_id)
    blocks_settle(blocks)
    blocks_ensure_words(blocks, word_pool)
    st.session_state["blk_blocks"] = blocks
    st.session_state["blk_next_id"] = next_id
    st.session_state["blk_score"] = 0
    st.session_state["blk_cleared"] = 0
    st.session_state["blk_turns"] = 0
    st.session_state["blk_best"] = max(st.session_state.get("blk_best", 0), 0)
    st.session_state["blk_over"] = False
    st.session_state["blk_status"] = "Ketik kata asosiasi lalu tekan Enter (model LSA dari 80.000 ulasan Steam)."
    st.session_state["blk_ranks"] = []
    st.session_state["blk_last_clue"] = ""
    st.session_state["blk_fx"] = None


def render_blocks_board_html(blocks, fx_data, game_over):
    blocks_json = json.dumps(blocks)
    fx_json = json.dumps(fx_data)
    over_js = "true" if game_over else "false"
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      html, body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
      .shell {{
        background: #0b0718;
        background-image: repeating-linear-gradient(to bottom, rgba(255,255,255,0.03) 0, rgba(255,255,255,0.03) 1px, transparent 1px, transparent 4px);
        border: 2px solid #2b2447;
        border-radius: 6px;
        padding: 12px 16px 14px;
      }}
      .shell.shake {{ animation: shake 0.34s ease; }}
      .hazard {{
        height: 12px; border-radius: 2px; margin-bottom: 8px;
        background-image: repeating-linear-gradient(-45deg, #787878 0, #787878 10px, #2e2e2e 10px, #2e2e2e 20px);
      }}
      .hazard.danger {{ animation: hazardPulse 0.9s ease-in-out infinite; }}
      .board {{ position: relative; width: 100%; height: 420px; background: rgba(8,4,20,0.68); overflow: hidden; }}
      .blk {{
        position: absolute; border-radius: 6px; display: flex; align-items: center; justify-content: center;
        box-shadow: inset 0 -4px 0 rgba(0,0,0,0.22), inset 0 2px 0 rgba(255,255,255,0.18);
        transition: top 0.32s cubic-bezier(0.34,1.32,0.64,1);
        overflow: hidden;
      }}
      .red {{ background: #d9483b; }}
      .blue {{ background: #52b7e6; }}
      .green {{ background: #a9d633; }}
      .purple {{ background: #8d60cf; }}
      .word {{
        color: #fff; font-family: Consolas, monospace; font-size: 13px; font-weight: 700;
        text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding: 0 4px;
      }}
      .blk.drop {{ animation: dropIn 0.42s cubic-bezier(0.22,1.25,0.45,1) both; }}
      .blk.clear {{ animation: shatter 0.38s ease forwards; z-index: 6; }}
      .blk.win {{ box-shadow: 0 0 0 3px #fff, 0 0 22px #beee11; z-index: 7; }}
      .particle {{
        position: absolute; border-radius: 2px; pointer-events: none; z-index: 8;
        animation: fly 0.6s ease-out forwards;
      }}
      .score-pop {{
        position: absolute; transform: translate(-50%,-50%); font-family: Consolas, monospace;
        font-size: 20px; font-weight: 800; color: #beee11; z-index: 12;
        text-shadow: -1px -1px 0 #000, 1px 1px 0 #000, 0 0 10px rgba(190,238,17,0.85);
        animation: floatUp 0.95s ease-out forwards;
      }}
      .over {{
        position: absolute; inset: 0; background: rgba(11,7,24,0.86);
        display: flex; align-items: center; justify-content: center; z-index: 15;
        font-family: Consolas, monospace; color: #ff9f93; font-size: 28px; font-weight: 800;
        letter-spacing: 0.08em;
      }}
      @keyframes dropIn {{
        0% {{ transform: translateY(-90%); opacity: 0; }}
        100% {{ transform: translateY(0); opacity: 1; }}
      }}
      @keyframes shatter {{
        0% {{ transform: scale(1); filter: brightness(1.5); opacity: 1; }}
        100% {{ transform: scale(0.15) rotate(10deg); filter: brightness(2.8); opacity: 0; }}
      }}
      @keyframes fly {{
        0% {{ transform: translate(0,0) scale(1); opacity: 1; }}
        100% {{ transform: translate(var(--dx), var(--dy)) scale(0.2) rotate(var(--rot)); opacity: 0; }}
      }}
      @keyframes floatUp {{
        0% {{ transform: translate(-50%, -20%) scale(0.75); opacity: 0; }}
        25% {{ opacity: 1; }}
        100% {{ transform: translate(-50%, -150%) scale(1.05); opacity: 0; }}
      }}
      @keyframes shake {{
        0%,100% {{ transform: translate(0,0); }}
        20% {{ transform: translate(-4px,2px); }}
        40% {{ transform: translate(4px,-2px); }}
        60% {{ transform: translate(-3px,-1px); }}
        80% {{ transform: translate(3px,2px); }}
      }}
      @keyframes hazardPulse {{
        0%,100% {{ filter: brightness(1); }}
        50% {{ filter: brightness(1.35) sepia(0.85) hue-rotate(-38deg) saturate(4); }}
      }}
    </style>
    </head>
    <body>
    <div class="shell" id="shell">
      <div class="hazard" id="hazard"></div>
      <div class="board" id="board"></div>
    </div>
    <script>
      const COLS = {GAME_COLS}, ROWS = {GAME_ROWS};
      const HEX = {{ red:'#d9483b', blue:'#52b7e6', green:'#a9d633', purple:'#8d60cf' }};
      const board = document.getElementById('board');
      const shell = document.getElementById('shell');
      const hazard = document.getElementById('hazard');
      const blocks = {blocks_json};
      const fx = {fx_json};
      const isOver = {over_js};

      function draw(list, dropIds) {{
        board.innerHTML = '';
        list.forEach(b => {{
          const d = document.createElement('div');
          d.className = 'blk ' + b.color + (dropIds && dropIds.has(b.id) ? ' drop' : '');
          d.style.left = `calc(${{b.col * (100/COLS)}}% + 2px)`;
          d.style.top = `calc(${{b.row * (100/ROWS)}}% + 2px)`;
          d.style.width = `calc(${{b.w * (100/COLS)}}% - 4px)`;
          d.style.height = `calc(${{100/ROWS}}% - 4px)`;
          if (b.word) {{
            const s = document.createElement('span');
            s.className = 'word';
            s.textContent = b.word.charAt(0).toUpperCase() + b.word.slice(1);
            d.appendChild(s);
          }}
          board.appendChild(d);
        }});
        const danger = !isOver && list.some(b => b.row <= 2);
        hazard.classList.toggle('danger', danger);
        if (isOver) {{
          const o = document.createElement('div');
          o.className = 'over';
          o.textContent = 'GAME OVER';
          board.appendChild(o);
        }}
      }}

      if (fx && fx.cleared && fx.cleared.length > 0) {{
        const prev = fx.prev || [];
        const clearIds = new Set(fx.cleared.map(b => b.id));
        const spawnedIds = new Set(fx.spawned_ids || []);
        draw(prev, null);
        shell.classList.add('shake');
        const bw = board.clientWidth, bh = board.clientHeight;
        let sx = 0, sy = 0;
        Array.from(board.children).forEach((el, idx) => {{
          const b = prev[idx];
          if (b && clearIds.has(b.id)) {{
            el.classList.add('clear');
            if (b.id === fx.target_id) el.classList.add('win');
            const cx = ((b.col + b.w/2)/COLS) * bw;
            const cy = ((b.row + 0.5)/ROWS) * bh;
            sx += cx; sy += cy;
            for (let i = 0; i < 8; i++) {{
              const p = document.createElement('div');
              p.className = 'particle';
              const sz = 5 + Math.random()*6;
              p.style.width = sz + 'px'; p.style.height = sz + 'px';
              p.style.left = cx + 'px'; p.style.top = cy + 'px';
              p.style.background = i % 3 === 0 ? '#fff' : (HEX[b.color] || '#fff');
              const ang = Math.random()*Math.PI*2;
              const spd = 35 + Math.random()*75;
              p.style.setProperty('--dx', (Math.cos(ang)*spd).toFixed(1) + 'px');
              p.style.setProperty('--dy', (Math.sin(ang)*spd + 20).toFixed(1) + 'px');
              p.style.setProperty('--rot', ((Math.random()-0.5)*300).toFixed(0) + 'deg');
              board.appendChild(p);
            }}
          }}
        }});
        const pop = document.createElement('div');
        pop.className = 'score-pop';
        pop.style.left = Math.max(55, Math.min(bw-55, sx/fx.cleared.length)) + 'px';
        pop.style.top = Math.max(30, sy/fx.cleared.length) + 'px';
        pop.textContent = fx.cleared.length >= 3 ? `COMBO x${{fx.cleared.length}}! +${{fx.earned}}` : `+${{fx.earned}}`;
        board.appendChild(pop);
        setTimeout(() => draw(blocks, spawnedIds), 400);
      }} else {{
        draw(blocks, new Set(blocks.map(b => b.id)));
      }}
    </script>
    </body>
    </html>
    """


def main():
    inject_styles()
    service = load_service()

    st.markdown(
        """
        <div class="steam-brand-bar">
            <svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
                <circle cx="18" cy="18" r="17" fill="#23374c" stroke="#66c0f4" stroke-width="1.5" />
                <circle cx="23.5" cy="12.5" r="5" fill="none" stroke="#c7d5e0" stroke-width="2.4" />
                <circle cx="23.5" cy="12.5" r="2.2" fill="#c7d5e0" />
                <line x1="12.5" y1="22" x2="20" y2="15.8" stroke="#c7d5e0" stroke-width="3.2" stroke-linecap="round" />
                <circle cx="12.5" cy="22" r="3.4" fill="#171d25" stroke="#c7d5e0" stroke-width="2.2" />
                <line x1="3" y1="18.2" x2="10.2" y2="21.1" stroke="#66c0f4" stroke-width="3.2" stroke-linecap="round" />
            </svg>
            <span class="steam-brand-title">STEAM REVIEW AI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "PREDIKSI ULASAN"

    nav_items = [
        "PREDIKSI ULASAN",
        "REKOMENDASI GAME",
        "MINI GAME",
        "STATISTIK GAME",
    ]
    st.markdown('<div class="steam-nav-wrap">', unsafe_allow_html=True)
    nav_cols = st.columns([1.2, 1.35, 0.95, 1.15, 2.35])
    for col, label in zip(nav_cols[:4], nav_items):
        with col:
            btn_type = "primary" if st.session_state["active_tab"] == label else "secondary"
            if st.button(label, key=f"nav_{label}", type=btn_type, use_container_width=True):
                st.session_state["active_tab"] = label
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    active_tab = st.session_state["active_tab"]

    if active_tab == "PREDIKSI ULASAN":
        st.markdown('<h1 class="steam-h1">Analisis Sentimen Ulasan Steam</h1>', unsafe_allow_html=True)
        with st.form("predict_form"):
            review_text = st.text_area(
                "Tulis atau Tempel Ulasan Game (Bahasa Inggris)",
                height=140,
                max_chars=5000,
                placeholder="Contoh: This game has an amazing story, responsive combat, and hours of engaging exploration. Totally worth the price.",
            )
            c1, c2 = st.columns([3, 1])
            with c1:
                lime_options = ["BiLSTM_Tuned (Cepat)"]
                if service.distilbert_model is not None:
                    lime_options.append("DistilBERT")
                lime_choice = st.selectbox("Sumber Sorotan LIME", lime_options)
            with c2:
                st.write("")
                st.write("")
                submitted = st.form_submit_button("Analisis Ulasan", type="primary", use_container_width=True)

        if submitted:
            cleaned_in = review_text.strip()
            if not cleaned_in:
                st.error("Silakan masukkan teks ulasan terlebih dahulu.")
            elif len(cleaned_in.split()) < 3:
                st.error("Masukkan ulasan minimal 3 kata agar analisis lebih bermakna.")
            else:
                lime_key = "distilbert" if lime_choice == "DistilBERT" else "lstm"
                with st.spinner("Menganalisis ulasan dan menghitung sorotan LIME..."):
                    pred = service.predict(cleaned_in, lime_model=lime_key)
                col_l, col_r = st.columns(2)
                with col_l:
                    render_model_card(pred["lstm"], "BiLSTM_Tuned")
                with col_r:
                    render_model_card(pred["distilbert"], "DistilBERT")
                render_lime_panel(pred["cleaned_text"], pred["lime"])

    elif active_tab == "REKOMENDASI GAME":
        st.markdown('<h1 class="steam-h1">Rekomendasi Game Berdasarkan Ulasan</h1>', unsafe_allow_html=True)
        if "rec_query" not in st.session_state:
            st.session_state["rec_query"] = ""

        chip_cols = st.columns(5)
        presets = [
            ("Open world RPG", "open world rpg with great story and exploration"),
            ("Co-op shooter", "fun multiplayer co-op shooting game with friends"),
            ("Dark fantasy", "hard boss fights dark fantasy action combat"),
            ("Simulation", "relaxing farming building simulation game"),
            ("Katalog", ""),
        ]
        for col, (label, qval) in zip(chip_cols, presets):
            with col:
                if st.button(label, key=f"chip_{label}", use_container_width=True):
                    st.session_state["rec_query"] = qval

        with st.form("rec_form"):
            sc1, sc2, sc3 = st.columns([5, 1.2, 1.2])
            with sc1:
                query_input = st.text_input(
                    "Cari ulasan",
                    value=st.session_state["rec_query"],
                    placeholder="Search reviews or game features",
                    label_visibility="collapsed",
                )
            with sc2:
                top_k = st.selectbox("Jumlah", [4, 8, 12], index=1, label_visibility="collapsed")
            with sc3:
                search_clicked = st.form_submit_button("Cari", type="primary", use_container_width=True)
            if search_clicked:
                st.session_state["rec_query"] = query_input.strip()

        active_q = st.session_state["rec_query"].strip()
        if active_q:
            res = service.recommend_games(active_q, top_k=top_k)
            if not res["matched"]:
                st.markdown(f'<div class="unavailable-box">{html.escape(res["message"])}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<h2 class="steam-h2">Hasil Pencarian untuk "{html.escape(active_q)}"</h2>', unsafe_allow_html=True)
                games = res["recommendations"]
                for i in range(0, len(games), 4):
                    cols = st.columns(4)
                    for j, game in enumerate(games[i : i + 4]):
                        with cols[j]:
                            render_game_tile(game, f"#{i + j + 1} | {game['similarity']:.3f}", show_snippet=True)
        else:
            cat = service.get_catalog(limit=12)
            st.markdown('<h2 class="steam-h2">Katalog Game Teratas di Dataset</h2>', unsafe_allow_html=True)
            games = cat["games"]
            for i in range(0, len(games), 4):
                cols = st.columns(4)
                for j, game in enumerate(games[i : i + 4]):
                    with cols[j]:
                        render_game_tile(game, f"#{i + j + 1}", show_snippet=False)

    elif active_tab == "MINI GAME":
        st.markdown('<h1 class="steam-h1">Semantris Blocks: Edisi Ulasan Steam</h1>', unsafe_allow_html=True)
        if service.blocks_data is None:
            st.warning(service.blocks_error or "Model Semantris Blocks belum tersedia.")
        else:
            word_pool = service.blocks_data["board_pool"]
            if "blk_blocks" not in st.session_state:
                init_blocks_state(word_pool)

            top_l, top_r = st.columns([5, 1])
            with top_r:
                if st.button("Mulai Ulang", key="blk_restart", use_container_width=True):
                    init_blocks_state(word_pool)
                    st.rerun()

            st.markdown(
                f"""
                <div class="hud-grid">
                    <div class="hud-stat"><span class="hud-label">SKOR</span><span class="hud-value">{st.session_state['blk_score']}</span></div>
                    <div class="hud-stat"><span class="hud-label">REKOR</span><span class="hud-value">{st.session_state['blk_best']}</span></div>
                    <div class="hud-stat"><span class="hud-label">HANCUR</span><span class="hud-value">{st.session_state['blk_cleared']}</span></div>
                    <div class="hud-stat"><span class="hud-label">LANGKAH</span><span class="hud-value">{st.session_state['blk_turns']}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            components.html(
                render_blocks_board_html(
                    st.session_state["blk_blocks"],
                    st.session_state.get("blk_fx"),
                    st.session_state["blk_over"],
                ),
                height=468,
            )

            st.caption(st.session_state["blk_status"])
            with st.form("blocks_form", clear_on_submit=True):
                bc1, bc2 = st.columns([5, 1])
                with bc1:
                    clue = st.text_input(
                        "Petunjuk",
                        placeholder="Contoh: scary, sword, broken, fast, team",
                        label_visibility="collapsed",
                        disabled=st.session_state["blk_over"],
                    )
                with bc2:
                    send_clue = st.form_submit_button("KIRIM", type="primary", use_container_width=True, disabled=st.session_state["blk_over"])

            if send_clue:
                blocks = st.session_state["blk_blocks"]
                board_words = [b["word"] for b in blocks if b["word"]]
                try:
                    ranked = service.rank_blocks_words(clue, board_words)
                    if not ranked["matched"] or not ranked["best_word"]:
                        st.session_state["blk_status"] = ranked["message"]
                        st.session_state["blk_fx"] = None
                    else:
                        prev_snapshot = [dict(b) for b in blocks]
                        target = next((b for b in blocks if b["word"] == ranked["best_word"]), None)
                        if target is not None:
                            to_clear = blocks_flood_fill(blocks, target)
                            cleared_blocks = [dict(b) for b in blocks if b["id"] in to_clear]
                            clear_qty = len(cleared_blocks)
                            combo = (clear_qty - 2) * 50 if clear_qty >= 3 else 0
                            earned = clear_qty * 100 + max(0, round(ranked["best_score"] * 60)) + combo

                            remaining = [b for b in blocks if b["id"] not in to_clear]
                            blocks_settle(remaining)
                            drop_count = 1 if clear_qty >= 4 else (2 if clear_qty >= 2 else 3)
                            next_id = st.session_state["blk_next_id"]
                            spawned_ids = []
                            for _ in range(drop_count):
                                sp, next_id = blocks_spawn(remaining, 0, 0.58, word_pool, next_id)
                                if sp is None:
                                    sp, next_id = blocks_spawn(remaining, 1, 0.58, word_pool, next_id)
                                if sp is not None:
                                    spawned_ids.append(sp["id"])
                            blocks_settle(remaining)
                            blocks_ensure_words(remaining, word_pool)

                            st.session_state["blk_blocks"] = remaining
                            st.session_state["blk_next_id"] = next_id
                            st.session_state["blk_score"] += earned
                            st.session_state["blk_cleared"] += clear_qty
                            st.session_state["blk_turns"] += 1
                            st.session_state["blk_best"] = max(st.session_state["blk_best"], st.session_state["blk_score"])
                            st.session_state["blk_over"] = any(b["row"] <= 0 for b in remaining)
                            st.session_state["blk_ranks"] = ranked["rankings"]
                            st.session_state["blk_last_clue"] = clue
                            st.session_state["blk_fx"] = {
                                "prev": prev_snapshot,
                                "cleared": cleared_blocks,
                                "target_id": target["id"],
                                "earned": earned,
                                "spawned_ids": spawned_ids,
                            }
                            if st.session_state["blk_over"]:
                                st.session_state["blk_status"] = "Tumpukan menyentuh garis bahaya. Klik Mulai Ulang untuk mengulang."
                            else:
                                st.session_state["blk_status"] = (
                                    f"{ranked['best_word'].capitalize()} cocok ({ranked['best_score']:.3f}). "
                                    f"{clear_qty} balok hancur, skor +{earned}."
                                )
                    st.rerun()
                except ValueError as exc:
                    st.session_state["blk_status"] = str(exc)
                    st.session_state["blk_fx"] = None
                    st.rerun()

            if st.session_state.get("blk_ranks"):
                items_html = "".join(
                    f'<div class="weight-item"><span>#{idx + 1} {html.escape(r["word"].capitalize())}</span>'
                    f'<span class="{"weight-pos" if idx == 0 else ""}">{r["similarity"]:.3f}</span></div>'
                    for idx, r in enumerate(st.session_state["blk_ranks"])
                )
                st.markdown(
                    f'<div class="steam-panel"><div style="color:#66c0f4;font-weight:600;font-size:0.86rem;">'
                    f'Peringkat Kemiripan Kata LSA (Petunjuk: "{html.escape(st.session_state["blk_last_clue"])}")</div>'
                    f'<div class="weights-grid">{items_html}</div></div>',
                    unsafe_allow_html=True,
                )

    elif active_tab == "STATISTIK GAME":
        st.markdown('<h1 class="steam-h1">Statistik Sentimen dan Filter Ulasan per Game</h1>', unsafe_allow_html=True)
        if service.game_stats is None:
            st.warning(service.game_stats_error or "Data statistik per game belum tersedia.")
        else:
            games_summary = service.game_stats["summary_list"]
            sf1, sf2 = st.columns([2, 3])
            with sf1:
                search_name = st.text_input("Cari Nama Game", placeholder="Ketik nama game...")
            filtered_list = (
                [g for g in games_summary if search_name.strip().lower() in g["app_name"].lower()]
                if search_name.strip()
                else games_summary
            )
            if not filtered_list:
                st.info("Tidak ada game yang cocok dengan pencarian.")
            else:
                labels = [f"{g['app_name']} ({g['total_reviews']:,} ulasan)" for g in filtered_list]
                with sf2:
                    selected_label = st.selectbox("Pilih Game", labels)
                selected_game = filtered_list[labels.index(selected_label)]

                rf1, rf2 = st.columns([2, 3])
                with rf1:
                    sent_choice = st.radio(
                        "Filter Sentimen",
                        ["Semua", "Direkomendasikan", "Tidak Direkomendasikan"],
                        horizontal=True,
                    )
                with rf2:
                    kw_filter = st.text_input("Saring Kata di Ulasan", placeholder="Ketik kata kunci...")

                sent_map = {
                    "Semua": "all",
                    "Direkomendasikan": "pos",
                    "Tidak Direkomendasikan": "neg",
                }
                detail = service.get_single_game_stats(
                    selected_game["app_id"], sentiment=sent_map[sent_choice], query=kw_filter
                )
                hero_img = get_game_image_src(detail["app_id"])
                st.markdown(
                    f"""
                    <div class="steam-panel stats-hero">
                        <img src="{hero_img}" alt="{html.escape(detail['app_name'])}" />
                        <div>
                            <div class="model-tag">App ID {html.escape(detail['app_id'])}</div>
                            <h2 style="margin:0.15rem 0 0.35rem;color:#fff;font-weight:500;">
                                <a href="{html.escape(detail['store_url'])}" target="_blank" style="color:#fff;text-decoration:none;">
                                    {html.escape(detail['app_name'])}
                                </a>
                            </h2>
                            <div class="steam-subtitle" style="margin:0;">
                                Menampilkan statistik dari {detail['total_reviews']:,} ulasan bersih berbahasa Inggris.
                            </div>
                        </div>
                    </div>
                    <div class="hud-grid">
                        <div class="hud-stat"><span class="hud-label">TOTAL ULASAN</span><span class="hud-value">{detail['total_reviews']:,}</span></div>
                        <div class="hud-stat"><span class="hud-label">DIREKOMENDASIKAN</span><span class="hud-value" style="color:#beee11;">{detail['pos_count']:,}</span></div>
                        <div class="hud-stat"><span class="hud-label">TIDAK DIREKOMENDASIKAN</span><span class="hud-value" style="color:#ff9f93;">{detail['neg_count']:,}</span></div>
                        <div class="hud-stat"><span class="hud-label">RATA-RATA KATA</span><span class="hud-value">{detail['avg_words_all']:.1f}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                pos_pct = detail["pos_rate"] * 100
                neg_pct = detail["neg_rate"] * 100
                max_len = max(detail["avg_words_pos"], detail["avg_words_neg"], 1.0)
                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown(
                        f"""
                        <div class="steam-panel">
                            <h2 class="steam-h2" style="margin-top:0;">Perbandingan Jumlah Ulasan</h2>
                            <div class="ratio-bar">
                                <div class="prob-fill-pos" style="width:{pos_pct:.1f}%;"></div>
                                <div class="prob-fill-neg" style="width:{neg_pct:.1f}%;"></div>
                            </div>
                            <div style="display:flex;justify-content:space-between;font-size:0.86rem;font-weight:700;">
                                <span style="color:#beee11;">{pos_pct:.1f}% Direkomendasikan</span>
                                <span style="color:#ff9f93;">{neg_pct:.1f}% Tidak Direkomendasikan</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_right:
                    st.markdown(
                        f"""
                        <div class="steam-panel">
                            <h2 class="steam-h2" style="margin-top:0;">Rata-rata Panjang Ulasan (Kata)</h2>
                            <div class="prob-row">
                                <div class="prob-label"><span>Direkomendasikan</span><strong>{detail['avg_words_pos']:.1f} kata</strong></div>
                                <div class="prob-track"><div class="prob-fill-pos" style="width:{max(4, detail['avg_words_pos']/max_len*100):.1f}%;"></div></div>
                            </div>
                            <div class="prob-row">
                                <div class="prob-label"><span>Tidak Direkomendasikan</span><strong>{detail['avg_words_neg']:.1f} kata</strong></div>
                                <div class="prob-track"><div class="prob-fill-neg" style="width:{max(4, detail['avg_words_neg']/max_len*100):.1f}%;"></div></div>
                            </div>
                            <div style="font-size:0.8rem;color:#8f98a0;">Median panjang seluruh ulasan game ini: {detail['median_words_all']} kata.</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                kw_l, kw_r = st.columns(2)
                with kw_l:
                    chips = "".join(
                        f'<span class="kw-chip kw-pos">{html.escape(w["word"])} ({w["count"]:,})</span>'
                        for w in detail["top_pos_words"]
                    ) or '<span class="steam-subtitle">Tidak ada ulasan positif.</span>'
                    st.markdown(f'<div class="steam-panel"><h2 class="steam-h2" style="margin-top:0;">Kata Kunci Dominan Positif</h2><div class="kw-chip-list">{chips}</div></div>', unsafe_allow_html=True)
                with kw_r:
                    chips = "".join(
                        f'<span class="kw-chip kw-neg">{html.escape(w["word"])} ({w["count"]:,})</span>'
                        for w in detail["top_neg_words"]
                    ) or '<span class="steam-subtitle">Tidak ada ulasan negatif.</span>'
                    st.markdown(f'<div class="steam-panel"><h2 class="steam-h2" style="margin-top:0;">Kata Kunci Dominan Negatif</h2><div class="kw-chip-list">{chips}</div></div>', unsafe_allow_html=True)

                st.markdown('<h2 class="steam-h2">Contoh Ulasan Pengguna</h2>', unsafe_allow_html=True)
                reviews = detail["reviews"]
                if not reviews:
                    st.markdown('<div class="unavailable-box">Tidak ada ulasan sampel yang cocok dengan filter saat ini.</div>', unsafe_allow_html=True)
                else:
                    for i in range(0, len(reviews), 2):
                        rc = st.columns(2)
                        for j, item in enumerate(reviews[i : i + 2]):
                            is_pos = item["label"] == 1
                            cls = "rev-pos" if is_pos else "rev-neg"
                            bcls = "verdict-pos" if is_pos else "verdict-neg"
                            blbl = "Direkomendasikan" if is_pos else "Tidak Direkomendasikan"
                            with rc[j]:
                                st.markdown(
                                    f"""
                                    <div class="rev-card {cls}">
                                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                                            <span class="verdict-badge {bcls}" style="margin:0;padding:0.2rem 0.55rem;font-size:0.75rem;">{blbl}</span>
                                            <span style="font-size:0.78rem;color:#8f98a0;">{item['word_count']} kata</span>
                                        </div>
                                        <div style="font-size:0.88rem;line-height:1.55;color:#c7d5e0;">{html.escape(item['text'])}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )


if __name__ == "__main__":
    main()
