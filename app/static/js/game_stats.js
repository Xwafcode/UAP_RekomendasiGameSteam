(function () {
  const searchEl = document.getElementById("statsGameSearch");
  const selectEl = document.getElementById("statsGameSelect");
  const errorEl = document.getElementById("statsError");
  const contentEl = document.getElementById("statsContent");
  const heroEl = document.getElementById("statsHero");

  const totalEl = document.getElementById("statTotalReviews");
  const posCountEl = document.getElementById("statPosCount");
  const negCountEl = document.getElementById("statNegCount");
  const avgWordsEl = document.getElementById("statAvgWords");

  const ratioFillPos = document.getElementById("ratioFillPos");
  const ratioFillNeg = document.getElementById("ratioFillNeg");
  const ratioLabelPos = document.getElementById("ratioLabelPos");
  const ratioLabelNeg = document.getElementById("ratioLabelNeg");

  const lenPosText = document.getElementById("lenPosText");
  const lenNegText = document.getElementById("lenNegText");
  const lenPosBar = document.getElementById("lenPosBar");
  const lenNegBar = document.getElementById("lenNegBar");
  const medianNoteEl = document.getElementById("statMedianNote");

  const posKeywordsEl = document.getElementById("posKeywords");
  const negKeywordsEl = document.getElementById("negKeywords");

  const filterButtons = document.querySelectorAll(".filter-btn");
  const reviewQueryEl = document.getElementById("statsReviewQuery");
  const reviewsMetaEl = document.getElementById("statsReviewsMeta");
  const reviewsListEl = document.getElementById("statsReviewsList");

  let allGames = [];
  let loaded = false;
  let currentAppId = "";
  let currentSentiment = "all";
  let queryTimer = null;

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.hidden = false;
  }

  function clearError() {
    errorEl.textContent = "";
    errorEl.hidden = true;
  }

  function populateSelect(list) {
    const prev = selectEl.value;
    selectEl.innerHTML = "";
    list.forEach((g) => {
      const opt = document.createElement("option");
      opt.value = g.app_id;
      opt.textContent = `${g.app_name} (${g.total_reviews.toLocaleString("id-ID")} ulasan)`;
      selectEl.appendChild(opt);
    });
    if (list.some((g) => g.app_id === prev)) {
      selectEl.value = prev;
    } else if (list.length > 0) {
      selectEl.value = list[0].app_id;
    }
  }

  function renderKeywords(container, items, cls) {
    container.innerHTML = "";
    if (!items || items.length === 0) {
      const empty = document.createElement("span");
      empty.className = "lime-meta";
      empty.textContent = "Tidak ada ulasan pada kelas ini di sampel data.";
      container.appendChild(empty);
      return;
    }
    items.forEach((entry) => {
      const chip = document.createElement("span");
      chip.className = `kw-chip ${cls}`;
      chip.textContent = `${entry.word} (${entry.count.toLocaleString("id-ID")})`;
      container.appendChild(chip);
    });
  }

  function renderHero(data) {
    heroEl.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "stats-hero-inner";

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "stats-hero-media";

    const img = document.createElement("img");
    img.className = "game-thumb";
    img.src = `/static/images/games/${data.app_id}.jpg`;
    img.alt = data.app_name;
    img.dataset.fallbackTried = "false";
    img.addEventListener("error", () => {
      if (img.dataset.fallbackTried === "false") {
        img.dataset.fallbackTried = "true";
        img.src =
          data.fallback_image_url ||
          `https://cdn.cloudflare.steamstatic.com/steam/apps/${data.app_id}/header.jpg`;
      } else {
        thumbWrap.innerHTML = "";
        const fb = document.createElement("div");
        fb.className = "game-thumb-fallback";
        fb.textContent = data.app_name;
        thumbWrap.appendChild(fb);
      }
    });
    thumbWrap.appendChild(img);

    const info = document.createElement("div");
    info.className = "stats-hero-info";

    const tag = document.createElement("span");
    tag.className = "model-tag";
    tag.textContent = `App ID ${data.app_id}`;

    const h2 = document.createElement("h2");
    h2.className = "stats-hero-title";
    const link = document.createElement("a");
    link.href = data.store_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = data.app_name;
    h2.appendChild(link);

    const desc = document.createElement("p");
    desc.className = "subtitle";
    desc.textContent = `Menampilkan statistik dari ${data.total_reviews.toLocaleString("id-ID")} ulasan bersih berbahasa Inggris.`;

    info.appendChild(tag);
    info.appendChild(h2);
    info.appendChild(desc);

    wrap.appendChild(thumbWrap);
    wrap.appendChild(info);
    heroEl.appendChild(wrap);
  }

  function renderReviews(data) {
    reviewsListEl.innerHTML = "";
    const list = data.reviews || [];
    const counts = data.available_sample_counts || { all: 0, pos: 0, neg: 0 };
    reviewsMetaEl.textContent =
      `Menampilkan ${list.length} ulasan sampel (tersedia ${counts.pos} positif, ${counts.neg} negatif).`;

    if (list.length === 0) {
      const box = document.createElement("div");
      box.className = "unavailable-box";
      box.textContent = "Tidak ada ulasan sampel yang cocok dengan filter saat ini.";
      reviewsListEl.appendChild(box);
      return;
    }

    list.forEach((item) => {
      const card = document.createElement("article");
      const isPos = item.label === 1;
      card.className = `steam-review-item ${isPos ? "rev-pos" : "rev-neg"}`;

      const head = document.createElement("div");
      head.className = "steam-review-head";

      const badge = document.createElement("span");
      badge.className = `verdict-badge compact-badge ${isPos ? "verdict-pos" : "verdict-neg"}`;
      badge.textContent = isPos ? "Direkomendasikan" : "Tidak Direkomendasikan";

      const wc = document.createElement("span");
      wc.className = "lime-meta";
      wc.textContent = `${item.word_count} kata`;

      head.appendChild(badge);
      head.appendChild(wc);

      const body = document.createElement("p");
      body.className = "steam-review-text";
      body.textContent = item.text;

      card.appendChild(head);
      card.appendChild(body);
      reviewsListEl.appendChild(card);
    });
  }

  async function loadGameDetail(appId) {
    if (!appId) {
      return;
    }
    currentAppId = appId;
    clearError();
    const q = encodeURIComponent(reviewQueryEl.value.trim());
    const url = `/api/stats/game/${encodeURIComponent(appId)}?sentiment=${encodeURIComponent(currentSentiment)}&q=${q}`;

    try {
      const res = await fetch(url);
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || "Gagal memuat statistik game.");
        return;
      }

      renderHero(data);

      totalEl.textContent = data.total_reviews.toLocaleString("id-ID");
      posCountEl.textContent = data.pos_count.toLocaleString("id-ID");
      negCountEl.textContent = data.neg_count.toLocaleString("id-ID");
      avgWordsEl.textContent = `${data.avg_words_all.toFixed(1)}`;

      const posPct = data.pos_rate * 100;
      const negPct = data.neg_rate * 100;
      ratioFillPos.style.width = `${posPct}%`;
      ratioFillNeg.style.width = `${negPct}%`;
      ratioLabelPos.textContent = `${posPct.toFixed(1)}% Direkomendasikan`;
      ratioLabelNeg.textContent = `${negPct.toFixed(1)}% Tidak Direkomendasikan`;

      const maxLen = Math.max(data.avg_words_pos, data.avg_words_neg, 1);
      lenPosText.textContent = `${data.avg_words_pos.toFixed(1)} kata`;
      lenNegText.textContent = `${data.avg_words_neg.toFixed(1)} kata`;
      lenPosBar.style.width = `${Math.max(4, (data.avg_words_pos / maxLen) * 100)}%`;
      lenNegBar.style.width = `${Math.max(4, (data.avg_words_neg / maxLen) * 100)}%`;
      medianNoteEl.textContent = `Median panjang seluruh ulasan game ini: ${data.median_words_all} kata.`;

      renderKeywords(posKeywordsEl, data.top_pos_words, "kw-pos");
      renderKeywords(negKeywordsEl, data.top_neg_words, "kw-neg");
      renderReviews(data);

      contentEl.hidden = false;
    } catch (err) {
      showError("Tidak dapat terhubung ke server untuk memuat statistik game.");
    }
  }

  async function initGameStats() {
    if (loaded) {
      return;
    }
    clearError();
    try {
      const res = await fetch("/api/stats/games");
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || "Gagal memuat daftar game.");
        return;
      }
      allGames = data.games || [];
      loaded = true;
      populateSelect(allGames);
      if (allGames.length > 0) {
        loadGameDetail(selectEl.value);
      }
    } catch (err) {
      showError("Tidak dapat terhubung ke server untuk memuat daftar game.");
    }
  }

  searchEl.addEventListener("input", () => {
    const keyword = searchEl.value.trim().toLowerCase();
    const filtered = keyword
      ? allGames.filter((g) => g.app_name.toLowerCase().includes(keyword))
      : allGames;
    populateSelect(filtered);
    if (filtered.length > 0 && selectEl.value !== currentAppId) {
      loadGameDetail(selectEl.value);
    }
  });

  selectEl.addEventListener("change", () => {
    loadGameDetail(selectEl.value);
  });

  filterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentSentiment = btn.getAttribute("data-sentiment") || "all";
      filterButtons.forEach((b) => b.classList.toggle("active", b === btn));
      loadGameDetail(currentAppId);
    });
  });

  reviewQueryEl.addEventListener("input", () => {
    if (queryTimer) {
      clearTimeout(queryTimer);
    }
    queryTimer = setTimeout(() => {
      loadGameDetail(currentAppId);
    }, 180);
  });

  window.initGameStats = initGameStats;
})();
