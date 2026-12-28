(function () {
  const COLS = 10;
  const ROWS = 10;
  const COLORS = ["red", "blue", "green", "purple"];
  const COLOR_HEX = {
    red: "#d9483b",
    blue: "#52b7e6",
    green: "#a9d633",
    purple: "#8d60cf",
  };

  let wordPool = [];
  let initialized = false;
  let blocks = [];
  let nextBlockId = 1;
  let score = 0;
  let best = 0;
  let clearedCount = 0;
  let turns = 0;
  let busy = false;
  let gameOver = false;

  const boardEl = document.getElementById("blocksBoard");
  const boardWrapEl = boardEl ? boardEl.parentElement : null;
  const shellEl = boardWrapEl ? boardWrapEl.parentElement : null;
  const hazardEl = shellEl ? shellEl.querySelector(".arcade-hazard") : null;
  const formEl = document.getElementById("blocksForm");
  const inputEl = document.getElementById("blocksInput");
  const submitBtn = document.getElementById("blocksSubmitBtn");
  const statusEl = document.getElementById("blocksStatusText");
  const scoreEl = document.getElementById("blocksScore");
  const bestEl = document.getElementById("blocksBest");
  const clearedEl = document.getElementById("blocksCleared");
  const turnsEl = document.getElementById("blocksTurns");
  const restartBtn = document.getElementById("blocksRestartBtn");
  const playAgainBtn = document.getElementById("blocksPlayAgainBtn");
  const gameOverEl = document.getElementById("blocksGameOver");
  const gameOverSummaryEl = document.getElementById("blocksGameOverSummary");
  const ranksPanelEl = document.getElementById("blocksRanksPanel");
  const ranksClueEl = document.getElementById("blocksRanksClue");
  const ranksListEl = document.getElementById("blocksRanksList");

  let fxLayer = null;
  if (boardWrapEl) {
    fxLayer = document.createElement("div");
    fxLayer.className = "arcade-fx-layer";
    boardWrapEl.appendChild(fxLayer);
  }

  try {
    best = Number(localStorage.getItem("steam_blocks_best") || "0");
  } catch (err) {
    best = 0;
  }

  function formatWord(word) {
    if (!word) {
      return "";
    }
    return word.charAt(0).toUpperCase() + word.slice(1);
  }

  function pickRandom(list) {
    return list[Math.floor(Math.random() * list.length)];
  }

  function bumpElement(el) {
    if (!el) {
      return;
    }
    el.classList.remove("is-bump");
    void el.offsetWidth;
    el.classList.add("is-bump");
  }

  function updateHud(withBump) {
    const prevScore = scoreEl.textContent;
    const prevBest = bestEl.textContent;
    const prevCleared = clearedEl.textContent;
    scoreEl.textContent = String(score);
    bestEl.textContent = String(best);
    clearedEl.textContent = String(clearedCount);
    turnsEl.textContent = String(turns);
    if (withBump) {
      if (scoreEl.textContent !== prevScore) {
        bumpElement(scoreEl);
      }
      if (bestEl.textContent !== prevBest) {
        bumpElement(bestEl);
      }
      if (clearedEl.textContent !== prevCleared) {
        bumpElement(clearedEl);
      }
    }
  }

  function updateDangerState() {
    if (!hazardEl) {
      return;
    }
    const inDanger = !gameOver && blocks.some((b) => b.row <= 2);
    hazardEl.classList.toggle("is-danger", inDanger);
  }

  function triggerShake() {
    if (!shellEl) {
      return;
    }
    shellEl.classList.remove("is-shaking");
    void shellEl.offsetWidth;
    shellEl.classList.add("is-shaking");
  }

  function triggerInputShake() {
    if (!formEl) {
      return;
    }
    formEl.classList.remove("is-invalid");
    void formEl.offsetWidth;
    formEl.classList.add("is-invalid");
  }

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle("is-error", Boolean(isError));
  }

  function buildOccupancyGrid(excludeId) {
    const grid = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
    blocks.forEach((b) => {
      if (b.id === excludeId) {
        return;
      }
      for (let dc = 0; dc < b.w; dc += 1) {
        if (b.row >= 0 && b.row < ROWS && b.col + dc >= 0 && b.col + dc < COLS) {
          grid[b.row][b.col + dc] = b.id;
        }
      }
    });
    return grid;
  }

  function canPlace(row, col, w, grid) {
    if (row < 0 || row >= ROWS || col < 0 || col + w > COLS) {
      return false;
    }
    for (let dc = 0; dc < w; dc += 1) {
      if (grid[row][col + dc] !== null) {
        return false;
      }
    }
    return true;
  }

  function settleGravity() {
    let moved = true;
    while (moved) {
      moved = false;
      const sorted = [...blocks].sort((a, b) => b.row - a.row);
      sorted.forEach((b) => {
        const grid = buildOccupancyGrid(b.id);
        let targetRow = b.row;
        while (targetRow + 1 < ROWS && canPlace(targetRow + 1, b.col, b.w, grid)) {
          targetRow += 1;
        }
        if (targetRow !== b.row) {
          b.row = targetRow;
          moved = true;
        }
      });
    }
  }

  function activeWordSet() {
    const set = new Set();
    blocks.forEach((b) => {
      if (b.word) {
        set.add(b.word);
      }
    });
    return set;
  }

  function pickUnusedWord() {
    const used = activeWordSet();
    const candidates = wordPool.filter((w) => !used.has(w));
    if (candidates.length === 0) {
      return pickRandom(wordPool);
    }
    return pickRandom(candidates);
  }

  function spawnBlockAtRow(row, labelChance, isFreshDrop) {
    const grid = buildOccupancyGrid(null);
    const possibleWidths = [1, 2, 2, 3];
    const w = pickRandom(possibleWidths);
    let validCols = [];
    for (let c = 0; c <= COLS - w; c += 1) {
      if (canPlace(row, c, w, grid)) {
        validCols.push(c);
      }
    }
    let finalWidth = w;
    if (validCols.length === 0 && w > 1) {
      for (let c = 0; c < COLS; c += 1) {
        if (canPlace(row, c, 1, grid)) {
          validCols.push(c);
        }
      }
      finalWidth = 1;
    }
    if (validCols.length === 0) {
      return null;
    }

    const col = pickRandom(validCols);
    const wantWord = Math.random() < labelChance && wordPool.length > 0;
    const blk = {
      id: nextBlockId++,
      row,
      col,
      w: finalWidth,
      color: pickRandom(COLORS),
      word: wantWord ? pickUnusedWord() : null,
      clearing: false,
      winning: false,
      scanning: false,
      dropping: Boolean(isFreshDrop),
    };
    blocks.push(blk);
    return blk;
  }

  function ensureEnoughWords() {
    let labeledCount = blocks.filter((b) => Boolean(b.word)).length;
    if (labeledCount >= 10) {
      return;
    }
    const unlabeled = blocks.filter((b) => !b.word);
    for (let i = unlabeled.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = unlabeled[i];
      unlabeled[i] = unlabeled[j];
      unlabeled[j] = tmp;
    }
    while (labeledCount < 10 && unlabeled.length > 0) {
      const pick = unlabeled.pop();
      pick.word = pickUnusedWord();
      labeledCount += 1;
    }
  }

  function syncBlockElements() {
    const cellW = 100 / COLS;
    const cellH = 100 / ROWS;
    const liveIds = new Set(blocks.map((b) => String(b.id)));

    Array.from(boardEl.children).forEach((node) => {
      if (!liveIds.has(node.dataset.id)) {
        node.remove();
      }
    });

    const nodeMap = new Map();
    Array.from(boardEl.children).forEach((node) => {
      nodeMap.set(node.dataset.id, node);
    });

    blocks.forEach((b) => {
      const key = String(b.id);
      let div = nodeMap.get(key);
      if (!div) {
        div = document.createElement("div");
        div.dataset.id = key;
        boardEl.appendChild(div);
      }

      div.className = `sem-block sem-${b.color}`;
      if (b.clearing) {
        div.classList.add("is-clearing");
      }
      if (b.winning) {
        div.classList.add("is-winning");
      }
      if (b.scanning) {
        div.classList.add("is-scanning");
      }
      if (b.dropping) {
        div.classList.add("is-dropping");
      }

      div.style.left = `calc(${b.col * cellW}% + 2px)`;
      div.style.top = `calc(${b.row * cellH}% + 2px)`;
      div.style.width = `calc(${b.w * cellW}% - 4px)`;
      div.style.height = `calc(${cellH}% - 4px)`;

      const existingSpan = div.querySelector(".sem-block-word");
      if (b.word) {
        if (existingSpan) {
          existingSpan.textContent = formatWord(b.word);
        } else {
          const span = document.createElement("span");
          span.className = "sem-block-word";
          span.textContent = formatWord(b.word);
          div.appendChild(span);
        }
      } else if (existingSpan) {
        existingSpan.remove();
      }
    });

    updateDangerState();
  }

  function spawnShatterEffects(clearedBlocks, earned, clearQty) {
    if (!fxLayer || !boardWrapEl) {
      return;
    }
    const boardW = boardWrapEl.clientWidth;
    const boardH = boardWrapEl.clientHeight;
    if (boardW === 0 || boardH === 0) {
      return;
    }

    let sumX = 0;
    let sumY = 0;

    clearedBlocks.forEach((b) => {
      const bx = ((b.col + b.w / 2) / COLS) * boardW;
      const by = ((b.row + 0.5) / ROWS) * boardH;
      const bw = (b.w / COLS) * boardW;
      const bh = (1 / ROWS) * boardH;
      sumX += bx;
      sumY += by;

      const wave = document.createElement("div");
      wave.className = "sem-shockwave";
      wave.style.left = `${bx - bw / 2}px`;
      wave.style.top = `${by - bh / 2}px`;
      wave.style.width = `${bw}px`;
      wave.style.height = `${bh}px`;
      wave.style.borderColor = COLOR_HEX[b.color] || "#ffffff";
      fxLayer.appendChild(wave);
      setTimeout(() => wave.remove(), 460);

      const count = 8 + Math.min(6, b.w * 2);
      for (let i = 0; i < count; i += 1) {
        const p = document.createElement("div");
        p.className = "sem-particle";
        const size = 5 + Math.random() * 7;
        p.style.width = `${size}px`;
        p.style.height = `${size}px`;
        p.style.left = `${bx + (Math.random() - 0.5) * bw * 0.7}px`;
        p.style.top = `${by + (Math.random() - 0.5) * bh * 0.6}px`;
        p.style.background = i % 4 === 0 ? "#ffffff" : (COLOR_HEX[b.color] || "#ffffff");

        const angle = Math.random() * Math.PI * 2;
        const speed = 38 + Math.random() * 88;
        const dx = Math.cos(angle) * speed;
        const dy = Math.sin(angle) * speed + 24;
        const rot = `${Math.round((Math.random() - 0.5) * 320)}deg`;

        p.style.setProperty("--dx", `${dx.toFixed(1)}px`);
        p.style.setProperty("--dy", `${dy.toFixed(1)}px`);
        p.style.setProperty("--rot", rot);
        fxLayer.appendChild(p);
        setTimeout(() => p.remove(), 600);
      }
    });

    if (clearedBlocks.length > 0) {
      const avgX = sumX / clearedBlocks.length;
      const avgY = sumY / clearedBlocks.length;
      const floatEl = document.createElement("div");
      floatEl.className = `sem-float-score ${clearQty >= 3 ? "is-combo" : ""}`;
      floatEl.style.left = `${Math.max(48, Math.min(boardW - 48, avgX))}px`;
      floatEl.style.top = `${Math.max(30, avgY)}px`;
      floatEl.textContent = clearQty >= 3 ? `COMBO x${clearQty}! +${earned}` : `+${earned}`;
      fxLayer.appendChild(floatEl);
      setTimeout(() => floatEl.remove(), 960);
    }
  }

  function findConnectedSameColor(startBlock) {
    const grid = buildOccupancyGrid(null);
    const idMap = new Map(blocks.map((b) => [b.id, b]));
    const visited = new Set([startBlock.id]);
    const queue = [startBlock];

    while (queue.length > 0) {
      const curr = queue.shift();
      for (let dc = 0; dc < curr.w; dc += 1) {
        const r = curr.row;
        const c = curr.col + dc;
        const neighbors = [
          [r - 1, c],
          [r + 1, c],
          [r, c - 1],
          [r, c + 1],
        ];
        neighbors.forEach(([nr, nc]) => {
          if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) {
            return;
          }
          const nid = grid[nr][nc];
          if (nid === null || visited.has(nid)) {
            return;
          }
          const nb = idMap.get(nid);
          if (nb && nb.color === startBlock.color) {
            visited.add(nid);
            queue.push(nb);
          }
        });
      }
    }

    return visited;
  }

  function renderRankings(clue, rankings) {
    if (!rankings || rankings.length === 0) {
      ranksPanelEl.hidden = true;
      return;
    }
    ranksClueEl.textContent = `Petunjuk: "${clue}"`;
    ranksListEl.innerHTML = "";
    rankings.forEach((entry, idx) => {
      const item = document.createElement("div");
      item.className = "weight-item";

      const wordSpan = document.createElement("span");
      wordSpan.className = "weight-word";
      wordSpan.textContent = `#${idx + 1} ${formatWord(entry.word)}`;

      const valSpan = document.createElement("span");
      valSpan.className = idx === 0 ? "weight-val-pos" : "";
      valSpan.textContent = entry.similarity.toFixed(3);

      item.appendChild(wordSpan);
      item.appendChild(valSpan);
      ranksListEl.appendChild(item);
    });
    ranksPanelEl.hidden = false;
  }

  function checkCeilingGameOver() {
    const hitTop = blocks.some((b) => b.row <= 0);
    if (hitTop) {
      gameOver = true;
      inputEl.disabled = true;
      submitBtn.disabled = true;
      gameOverSummaryEl.textContent = `Skor akhir: ${score} | Balok hancur: ${clearedCount} | Rekor terbaik: ${best}`;
      gameOverEl.hidden = false;
      updateDangerState();
      setStatus("Tumpukan menyentuh garis bahaya. Klik Main Lagi untuk mengulang.", true);
      return true;
    }
    return false;
  }

  function setupNewBoard() {
    blocks = [];
    boardEl.innerHTML = "";
    if (fxLayer) {
      fxLayer.innerHTML = "";
    }
    nextBlockId = 1;
    score = 0;
    clearedCount = 0;
    turns = 0;
    busy = false;
    gameOver = false;
    gameOverEl.hidden = true;
    ranksPanelEl.hidden = true;
    ranksListEl.innerHTML = "";
    inputEl.disabled = false;
    submitBtn.disabled = false;
    inputEl.value = "";

    for (let r = ROWS - 1; r >= ROWS - 6; r -= 1) {
      const rowTarget = r === ROWS - 1 ? 5 : (r >= ROWS - 3 ? 4 : 3);
      for (let attempt = 0; attempt < rowTarget; attempt += 1) {
        spawnBlockAtRow(r, 0.56, true);
      }
    }
    settleGravity();
    ensureEnoughWords();
    syncBlockElements();
    setTimeout(() => {
      blocks.forEach((b) => {
        b.dropping = false;
      });
    }, 450);
    updateHud(false);
    setStatus("Ketik kata asosiasi lalu tekan Enter (model LSA dari 80.000 ulasan Steam).", false);
    inputEl.focus();
  }

  async function initBlocksGame() {
    if (initialized) {
      if (!gameOver) {
        inputEl.focus();
      }
      return;
    }
    setStatus("Memuat kosakata model LSA...", false);
    try {
      const res = await fetch("/api/blocks/words");
      const data = await res.json();
      if (!res.ok) {
        setStatus(data.error || "Gagal memuat kosakata Semantris Blocks.", true);
        return;
      }
      wordPool = data.board_pool || [];
      initialized = true;
      setupNewBoard();
    } catch (err) {
      setStatus("Tidak dapat terhubung ke server untuk memuat Semantris Blocks.", true);
    }
  }

  formEl.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy || gameOver || !initialized) {
      return;
    }
    const clue = inputEl.value.trim();
    if (!clue) {
      triggerInputShake();
      setStatus("Ketik minimal satu kata petunjuk bahasa Inggris.", true);
      return;
    }

    const boardWords = blocks.filter((b) => Boolean(b.word)).map((b) => b.word);
    if (boardWords.length === 0) {
      ensureEnoughWords();
      syncBlockElements();
    }

    busy = true;
    submitBtn.disabled = true;

    try {
      const res = await fetch("/api/blocks/rank", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clue, board_words: boardWords }),
      });
      const data = await res.json();
      if (!res.ok) {
        triggerInputShake();
        setStatus(data.error || "Petunjuk tidak valid.", true);
        busy = false;
        submitBtn.disabled = false;
        inputEl.select();
        return;
      }

      if (!data.matched || !data.best_word) {
        triggerInputShake();
        setStatus(data.message || "Kata belum dikenali di kosakata ulasan Steam.", true);
        renderRankings(clue, []);
        busy = false;
        submitBtn.disabled = false;
        inputEl.select();
        return;
      }

      renderRankings(clue, data.rankings);
      const targetBlock = blocks.find((b) => b.word === data.best_word);
      if (!targetBlock) {
        busy = false;
        submitBtn.disabled = false;
        return;
      }

      blocks.forEach((b) => {
        b.dropping = false;
        b.scanning = b.id === targetBlock.id;
      });
      syncBlockElements();
      setStatus(`AI mengunci kata ${formatWord(data.best_word)} (${data.best_score.toFixed(3)})...`, false);
      inputEl.value = "";

      setTimeout(() => {
        const toClear = findConnectedSameColor(targetBlock);
        const clearedBlocks = blocks.filter((b) => toClear.has(b.id));
        blocks.forEach((b) => {
          b.scanning = false;
          if (toClear.has(b.id)) {
            b.clearing = true;
          }
          if (b.id === targetBlock.id) {
            b.winning = true;
          }
        });
        syncBlockElements();

        const clearQty = toClear.size;
        const comboBonus = clearQty >= 3 ? (clearQty - 2) * 50 : 0;
        const earned = clearQty * 100 + Math.max(0, Math.round(data.best_score * 60)) + comboBonus;
        score += earned;
        clearedCount += clearQty;
        turns += 1;
        if (score > best) {
          best = score;
          try {
            localStorage.setItem("steam_blocks_best", String(best));
          } catch (err) {
          }
        }
        updateHud(true);
        spawnShatterEffects(clearedBlocks, earned, clearQty);
        if (clearQty >= 2) {
          triggerShake();
        }
        setStatus(
          `${formatWord(data.best_word)} cocok (${data.best_score.toFixed(3)}). ${clearQty} balok hancur, skor +${earned}.`,
          false
        );

        setTimeout(() => {
          blocks = blocks.filter((b) => !toClear.has(b.id));
          settleGravity();
          syncBlockElements();

          setTimeout(() => {
            const dropCount = clearQty >= 4 ? 1 : (clearQty >= 2 ? 2 : 3);
            for (let i = 0; i < dropCount; i += 1) {
              const spawned = spawnBlockAtRow(0, 0.58, true);
              if (!spawned) {
                spawnBlockAtRow(1, 0.58, true);
              }
            }
            settleGravity();
            ensureEnoughWords();
            syncBlockElements();

            setTimeout(() => {
              blocks.forEach((b) => {
                b.dropping = false;
              });
            }, 440);

            if (!checkCeilingGameOver()) {
              busy = false;
              submitBtn.disabled = false;
              inputEl.focus();
            }
          }, 220);
        }, 360);
      }, 320);
    } catch (err) {
      triggerInputShake();
      setStatus("Gagal terhubung ke server untuk menghitung kemiripan kata.", true);
      busy = false;
      submitBtn.disabled = false;
    }
  });

  restartBtn.addEventListener("click", () => {
    if (initialized) {
      setupNewBoard();
    } else {
      initBlocksGame();
    }
  });

  playAgainBtn.addEventListener("click", setupNewBoard);

  window.initBlocksGame = initBlocksGame;
})();
