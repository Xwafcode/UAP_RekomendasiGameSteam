const form = document.getElementById("predictForm");
const reviewInput = document.getElementById("reviewInput");
const charCount = document.getElementById("charCount");
const submitBtn = document.getElementById("submitBtn");
const errorBanner = document.getElementById("errorBanner");
const resultsSection = document.getElementById("resultsSection");
const limeModelSelect = document.getElementById("limeModelSelect");

const lstmTitle = document.getElementById("lstmTitle");
const lstmBody = document.getElementById("lstmBody");
const distilbertTitle = document.getElementById("distilbertTitle");
const distilbertBody = document.getElementById("distilbertBody");

const limeMeta = document.getElementById("limeMeta");
const highlightedReview = document.getElementById("highlightedReview");
const weightsList = document.getElementById("weightsList");

const tabPredict = document.getElementById("tabPredict");
const tabRecommend = document.getElementById("tabRecommend");
const tabGame = document.getElementById("tabGame");
const tabStats = document.getElementById("tabStats");
const viewPredict = document.getElementById("viewPredict");
const viewRecommend = document.getElementById("viewRecommend");
const viewGame = document.getElementById("viewGame");
const viewStats = document.getElementById("viewStats");

const recommendForm = document.getElementById("recommendForm");
const recommendInput = document.getElementById("recommendInput");
const topKSelect = document.getElementById("topKSelect");
const recommendBtn = document.getElementById("recommendBtn");
const recommendError = document.getElementById("recommendError");
const recommendHeading = document.getElementById("recommendHeading");
const recommendMeta = document.getElementById("recommendMeta");
const recommendList = document.getElementById("recommendList");
const showAllGamesBtn = document.getElementById("showAllGamesBtn");
const chipButtons = document.querySelectorAll(".chip-btn");

let catalogLoaded = false;

function switchTab(target) {
  const isPredict = target === "predict";
  const isRecommend = target === "recommend";
  const isGame = target === "game";
  const isStats = target === "stats";

  tabPredict.classList.toggle("active", isPredict);
  tabRecommend.classList.toggle("active", isRecommend);
  tabGame.classList.toggle("active", isGame);
  tabStats.classList.toggle("active", isStats);

  tabPredict.setAttribute("aria-selected", String(isPredict));
  tabRecommend.setAttribute("aria-selected", String(isRecommend));
  tabGame.setAttribute("aria-selected", String(isGame));
  tabStats.setAttribute("aria-selected", String(isStats));

  viewPredict.hidden = !isPredict;
  viewRecommend.hidden = !isRecommend;
  viewGame.hidden = !isGame;
  viewStats.hidden = !isStats;

  if (isRecommend && !catalogLoaded) {
    loadCatalog();
  }
  if (isGame && typeof window.initBlocksGame === "function") {
    window.initBlocksGame();
  }
  if (isStats && typeof window.initGameStats === "function") {
    window.initGameStats();
  }
}

tabPredict.addEventListener("click", () => switchTab("predict"));
tabRecommend.addEventListener("click", () => switchTab("recommend"));
tabGame.addEventListener("click", () => switchTab("game"));
tabStats.addEventListener("click", () => switchTab("stats"));

function updateCharCount() {
  charCount.textContent = `${reviewInput.value.length} / 5000 karakter`;
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.hidden = true;
}

function showRecommendError(message) {
  recommendError.textContent = message;
  recommendError.hidden = false;
}

function clearRecommendError() {
  recommendError.textContent = "";
  recommendError.hidden = true;
}

function formatPercent(val) {
  return `${(val * 100).toFixed(2)}%`;
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const db = data.models && data.models.distilbert;
    const dbOption = limeModelSelect.querySelector('option[value="distilbert"]');

    if (dbOption) {
      dbOption.disabled = !(db && db.loaded);
    }
    if (!(db && db.loaded)) {
      limeModelSelect.value = "lstm";
    }
  } catch (err) {
    limeModelSelect.value = "lstm";
  }
}

function renderModelCard(titleEl, bodyEl, payload, fallbackName) {
  titleEl.textContent = payload.model_name || fallbackName;
  bodyEl.innerHTML = "";

  if (!payload.available) {
    const box = document.createElement("div");
    box.className = "unavailable-box";
    box.textContent = payload.message || "Model belum tersedia.";
    bodyEl.appendChild(box);
    return;
  }

  const badge = document.createElement("span");
  const isPos = payload.prediction === 1;
  badge.className = `verdict-badge ${isPos ? "verdict-pos" : "verdict-neg"}`;
  badge.textContent = payload.label;
  bodyEl.appendChild(badge);

  const probGroup = document.createElement("div");
  probGroup.className = "prob-group";

  const rows = [
    {
      label: "Direkomendasikan",
      value: payload.prob_recommended,
      fillClass: "prob-fill-pos",
    },
    {
      label: "Tidak Direkomendasikan",
      value: payload.prob_not_recommended,
      fillClass: "prob-fill-neg",
    },
  ];

  rows.forEach((item) => {
    const row = document.createElement("div");
    row.className = "prob-row";

    const labelDiv = document.createElement("div");
    labelDiv.className = "prob-label";

    const nameSpan = document.createElement("span");
    nameSpan.textContent = item.label;

    const valSpan = document.createElement("strong");
    valSpan.textContent = formatPercent(item.value);

    labelDiv.appendChild(nameSpan);
    labelDiv.appendChild(valSpan);

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = `prob-fill ${item.fillClass}`;
    fill.style.width = `${Math.max(0, Math.min(100, item.value * 100))}%`;

    track.appendChild(fill);
    row.appendChild(labelDiv);
    row.appendChild(track);
    probGroup.appendChild(row);
  });

  bodyEl.appendChild(probGroup);
}

function renderLimeHighlight(text, limePayload) {
  highlightedReview.innerHTML = "";
  weightsList.innerHTML = "";

  if (!limePayload || !limePayload.available) {
    limeMeta.textContent = (limePayload && limePayload.message) || "Penjelasan LIME tidak tersedia.";
    highlightedReview.textContent = text;
    return;
  }

  limeMeta.textContent = `Dihasilkan dari model ${limePayload.source_model} (${limePayload.num_samples} sampel perturbasi).`;

  const weightMap = new Map();
  let maxAbs = 0;
  limePayload.weights.forEach((entry) => {
    const key = entry.word.toLowerCase();
    weightMap.set(key, entry.weight);
    const absVal = Math.abs(entry.weight);
    if (absVal > maxAbs) {
      maxAbs = absVal;
    }
  });

  const parts = text.split(/(\W+)/);
  parts.forEach((part) => {
    if (!part) {
      return;
    }
    const lower = part.toLowerCase();
    if (/^\w+$/.test(part) && weightMap.has(lower) && maxAbs > 0) {
      const w = weightMap.get(lower);
      const ratio = Math.min(1, Math.abs(w) / maxAbs);
      const alpha = (0.24 + ratio * 0.42).toFixed(2);
      const mark = document.createElement("mark");
      mark.className = "lime-token";
      mark.style.backgroundColor =
        w >= 0 ? `rgba(163, 207, 6, ${alpha})` : `rgba(224, 90, 71, ${alpha})`;
      mark.title = `Bobot LIME: ${w >= 0 ? "+" : ""}${w.toFixed(4)}`;
      mark.textContent = part;
      highlightedReview.appendChild(mark);
    } else {
      highlightedReview.appendChild(document.createTextNode(part));
    }
  });

  limePayload.weights.forEach((entry) => {
    const item = document.createElement("div");
    item.className = "weight-item";

    const wordSpan = document.createElement("span");
    wordSpan.className = "weight-word";
    wordSpan.textContent = entry.word;

    const valSpan = document.createElement("span");
    valSpan.className = entry.weight >= 0 ? "weight-val-pos" : "weight-val-neg";
    valSpan.textContent = `${entry.weight >= 0 ? "+" : ""}${entry.weight.toFixed(4)}`;

    item.appendChild(wordSpan);
    item.appendChild(valSpan);
    weightsList.appendChild(item);
  });
}

function buildSteamTile(game, badgeText, maxSim) {
  const tile = document.createElement("article");
  tile.className = "steam-tile";

  const media = document.createElement("a");
  media.className = "steam-tile-media";
  media.href = game.store_url || `https://store.steampowered.com/app/${game.app_id}/`;
  media.target = "_blank";
  media.rel = "noopener noreferrer";
  media.setAttribute("aria-label", game.app_name);

  const img = document.createElement("img");
  img.className = "game-thumb";
  img.src = `/static/images/games/${game.app_id}.jpg`;
  img.alt = game.app_name;
  img.loading = "lazy";
  img.dataset.fallbackTried = "false";
  img.addEventListener("error", () => {
    if (img.dataset.fallbackTried === "false") {
      img.dataset.fallbackTried = "true";
      img.src =
        game.fallback_image_url ||
        `https://cdn.cloudflare.steamstatic.com/steam/apps/${game.app_id}/header.jpg`;
    } else {
      media.innerHTML = "";
      const fallback = document.createElement("div");
      fallback.className = "game-thumb-fallback";
      fallback.textContent = game.app_name;
      media.appendChild(fallback);
    }
  });
  media.appendChild(img);

  const badgeBar = document.createElement("div");
  badgeBar.className = "steam-badge-bar";

  const accent = document.createElement("span");
  accent.className = "steam-badge-accent";
  accent.textContent = badgeText;

  const dark = document.createElement("span");
  dark.className = "steam-badge-dark";
  dark.textContent = `${(game.positive_rate * 100).toFixed(1)}% Positif`;

  badgeBar.appendChild(accent);
  badgeBar.appendChild(dark);
  media.appendChild(badgeBar);
  tile.appendChild(media);

  const body = document.createElement("div");
  body.className = "steam-tile-body";

  const title = document.createElement("h3");
  title.className = "game-name";
  const link = document.createElement("a");
  link.href = game.store_url || `https://store.steampowered.com/app/${game.app_id}/`;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = game.app_name;
  link.title = game.app_name;
  title.appendChild(link);
  body.appendChild(title);

  const meta = document.createElement("div");
  meta.className = "game-meta-row";
  const appIdEl = document.createElement("span");
  appIdEl.textContent = `App ID ${game.app_id}`;
  const countEl = document.createElement("span");
  countEl.textContent = `${game.positive_reviews.toLocaleString("id-ID")} ulasan +`;
  meta.appendChild(appIdEl);
  meta.appendChild(countEl);
  body.appendChild(meta);

  if (typeof game.similarity === "number" && maxSim > 0) {
    const track = document.createElement("div");
    track.className = "prob-track";
    const fill = document.createElement("div");
    fill.className = "prob-fill prob-fill-pos";
    fill.style.width = `${Math.max(8, Math.min(100, (game.similarity / maxSim) * 100))}%`;
    track.appendChild(fill);
    body.appendChild(track);
  }

  if (game.sample_reviews && game.sample_reviews.length > 0) {
    const topReview = game.sample_reviews[0];
    const snip = document.createElement("p");
    snip.className = "snippet-box";
    snip.textContent = `"${topReview.text}"`;
    snip.title = topReview.text;
    body.appendChild(snip);

    const note = document.createElement("span");
    note.className = "snippet-note";
    note.textContent = `Kemiripan cuplikan: ${(topReview.similarity * 100).toFixed(1)}%`;
    body.appendChild(note);
  }

  tile.appendChild(body);
  return tile;
}

async function loadCatalog() {
  recommendHeading.textContent = "Katalog Game Teratas di Dataset";
  recommendMeta.textContent = "Memuat katalog game...";
  recommendList.innerHTML = "";

  try {
    const res = await fetch("/api/games?limit=12");
    const data = await res.json();
    catalogLoaded = true;
    recommendMeta.textContent = `Menampilkan ${data.games.length} dari ${data.total_indexed_games} game terindeks.`;
    data.games.forEach((game, idx) => {
      recommendList.appendChild(buildSteamTile(game, `#${idx + 1}`, 0));
    });
  } catch (err) {
    recommendMeta.textContent = "Gagal memuat katalog game.";
  }
}

function renderRecommendations(data) {
  recommendList.innerHTML = "";

  if (!data.matched || !data.recommendations || data.recommendations.length === 0) {
    recommendHeading.textContent = "Tidak Ada Kecocokan";
    recommendMeta.textContent = data.message || "Belum ada game yang cocok.";
    const emptyBox = document.createElement("div");
    emptyBox.className = "unavailable-box";
    emptyBox.textContent = data.message || "Coba gunakan kata kunci bahasa Inggris lainnya.";
    recommendList.appendChild(emptyBox);
    return;
  }

  recommendHeading.textContent = `Hasil Pencarian untuk "${data.query}"`;
  recommendMeta.textContent = `Menampilkan ${data.recommendations.length} game teratas dari ${data.total_indexed_games} game terindeks.`;

  const maxSim = Math.max(...data.recommendations.map((g) => g.similarity), 0.0001);
  data.recommendations.forEach((game, idx) => {
    const badge = `#${idx + 1} | ${game.similarity.toFixed(3)}`;
    recommendList.appendChild(buildSteamTile(game, badge, maxSim));
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();

  const review = reviewInput.value.trim();
  if (!review) {
    showError("Silakan masukkan teks ulasan terlebih dahulu.");
    return;
  }
  if (review.split(/\s+/).length < 3) {
    showError("Masukkan ulasan minimal 3 kata agar analisis lebih bermakna.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Menganalisis...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        review,
        lime_model: limeModelSelect.value,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      showError(data.error || "Terjadi kesalahan saat menganalisis ulasan.");
      return;
    }

    renderModelCard(lstmTitle, lstmBody, data.lstm, "BiLSTM_Tuned");
    renderModelCard(distilbertTitle, distilbertBody, data.distilbert, "DistilBERT");
    renderLimeHighlight(data.cleaned_text || review, data.lime);
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    showError("Tidak dapat terhubung ke server prediksi. Pastikan server Flask sedang berjalan.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Analisis Ulasan";
  }
});

recommendForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearRecommendError();

  const query = recommendInput.value.trim();
  if (!query) {
    showRecommendError("Silakan masukkan kata kunci atau deskripsi game yang diinginkan.");
    return;
  }

  recommendBtn.disabled = true;
  recommendBtn.classList.add("is-loading");

  try {
    const response = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topKSelect.value),
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      showRecommendError(data.error || "Terjadi kesalahan saat mencari rekomendasi game.");
      return;
    }

    renderRecommendations(data);
  } catch (err) {
    showRecommendError("Tidak dapat terhubung ke server. Pastikan server Flask sedang berjalan.");
  } finally {
    recommendBtn.disabled = false;
    recommendBtn.classList.remove("is-loading");
  }
});

chipButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    recommendInput.value = btn.getAttribute("data-query") || "";
    clearRecommendError();
    recommendInput.focus();
  });
});

showAllGamesBtn.addEventListener("click", () => {
  recommendInput.value = "";
  clearRecommendError();
  loadCatalog();
});

reviewInput.addEventListener("input", updateCharCount);
updateCharCount();
fetchHealth();
