/**
 * Client-side Sentiment Analysis System for GitHub Pages.
 * Executes exact TF-IDF (word 1-2 ngrams + char_wb 3-5 ngrams) + Logistic Regression
 * inference using weights exported from scikit-learn, persists live feedback in
 * localStorage, updates the table, and redraws Bar + Donut charts dynamically.
 */

const STORAGE_KEY = "sentiment_analysis_live_entries_v1";
const SENTIMENT_ORDER = ["Positive", "Negative", "Neutral"];
const SENTIMENT_COLORS = {
  Positive: "#2ecc71",
  Negative: "#e74c3c",
  Neutral: "#95a5a6",
};

let MODEL_BUNDLE = null;
let ACTIVE_SENTIMENT = "ALL";

function preprocessText(text) {
  return String(text).trim().toLowerCase().replace(/\s+/g, " ");
}

function extractWordNgrams(cleanedText) {
  const matches = cleanedText.match(/[a-z0-9_]+(?:'[a-z0-9_]+)?/g) || [];
  const counts = new Map();
  for (let i = 0; i < matches.length; i++) {
    const uni = matches[i];
    counts.set(uni, (counts.get(uni) || 0) + 1);
    if (i + 1 < matches.length) {
      const bi = `${matches[i]} ${matches[i + 1]}`;
      counts.set(bi, (counts.get(bi) || 0) + 1);
    }
  }
  return counts;
}

function extractCharWbNgrams(cleanedText, minN = 3, maxN = 5) {
  const counts = new Map();
  if (!cleanedText) return counts;
  const words = cleanedText.split(" ");
  for (const rawWord of words) {
    if (!rawWord) continue;
    const w = ` ${rawWord} `;
    const wLen = w.length;
    for (let n = minN; n <= maxN; n++) {
      let offset = 0;
      if (n <= wLen) {
        const first = w.slice(0, n);
        counts.set(first, (counts.get(first) || 0) + 1);
      }
      while (offset + n < wLen) {
        offset += 1;
        const gram = w.slice(offset, offset + n);
        counts.set(gram, (counts.get(gram) || 0) + 1);
      }
      if (offset === 0) break;
    }
  }
  return counts;
}

function computeBlockLogits(ngramCounts, vocab, nClasses) {
  const weightedSum = new Array(nClasses).fill(0);
  let normSq = 0;

  for (const [term, count] of ngramCounts.entries()) {
    const entry = vocab[term];
    if (!entry) continue;
    const tf = 1.0 + Math.log(count);
    const tfidf = tf * entry[0];
    normSq += tfidf * tfidf;
    for (let c = 0; c < nClasses; c++) {
      weightedSum[c] += tfidf * entry[c + 1];
    }
  }

  if (normSq === 0) return weightedSum;
  const norm = Math.sqrt(normSq);
  return weightedSum.map((val) => val / norm);
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sumExp);
}

function predictSentiment(text) {
  const info = MODEL_BUNDLE.model_info;
  const classes = info.classes;
  const nClasses = classes.length;
  const cleaned = preprocessText(text);

  const wordCounts = extractWordNgrams(cleaned);
  const charCounts = extractCharWbNgrams(cleaned, 3, 5);

  const wordLogits = computeBlockLogits(wordCounts, info.word_vocab, nClasses);
  const charLogits = computeBlockLogits(charCounts, info.char_vocab, nClasses);

  const logits = info.intercept.map(
    (b, idx) => b + wordLogits[idx] + charLogits[idx]
  );
  const probs = softmax(logits);

  const probMap = {};
  let bestClass = classes[0];
  let bestProb = -1;
  classes.forEach((cls, idx) => {
    probMap[cls] = probs[idx];
    if (probs[idx] > bestProb) {
      bestProb = probs[idx];
      bestClass = cls;
    }
  });

  return {
    review_text: text,
    predicted_sentiment: bestClass,
    confidence: Number((probMap[bestClass] * 100).toFixed(2)),
    prob_positive: Number(((probMap.Positive || 0) * 100).toFixed(2)),
    prob_negative: Number(((probMap.Negative || 0) * 100).toFixed(2)),
    prob_neutral: Number(((probMap.Neutral || 0) * 100).toFixed(2)),
  };
}

function loadLiveEntries() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLiveEntries(entries) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function computeSummary(allRows) {
  const total = allRows.length;
  const counts = { Positive: 0, Negative: 0, Neutral: 0 };
  for (const row of allRows) {
    if (counts[row.predicted_sentiment] !== undefined) {
      counts[row.predicted_sentiment] += 1;
    }
  }
  const summaryMap = {};
  for (const cat of SENTIMENT_ORDER) {
    const count = counts[cat];
    const pct = total > 0 ? Number(((count / total) * 100).toFixed(2)) : 0;
    summaryMap[cat] = { Sentiment: cat, Count: count, Percentage: pct };
  }
  return summaryMap;
}

function drawBarChart(summaryMap, totalCount) {
  const canvas = document.getElementById("barChartCanvas");
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 360;
  const height = 250;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 34, right: 18, bottom: 38, left: 38 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const counts = SENTIMENT_ORDER.map((cat) => summaryMap[cat].Count);
  const maxVal = Math.max(1, ...counts);
  const yTop = maxVal + Math.max(2, Math.ceil(maxVal * 0.25));

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  const steps = 4;
  ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let i = 0; i <= steps; i++) {
    const val = Math.round((yTop / steps) * i);
    const y = pad.top + plotH - (val / yTop) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(String(val), pad.left - 6, y);
  }

  const slotW = plotW / SENTIMENT_ORDER.length;
  const barW = Math.min(54, slotW * 0.56);

  SENTIMENT_ORDER.forEach((cat, idx) => {
    const item = summaryMap[cat];
    const barH = (item.Count / yTop) * plotH;
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = pad.top + plotH - barH;

    ctx.fillStyle = SENTIMENT_COLORS[cat];
    ctx.fillRect(x, y, barW, barH);
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, barW, barH);

    ctx.fillStyle = "#1e293b";
    ctx.font = "bold 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${item.Count} (${item.Percentage.toFixed(1)}%)`, x + barW / 2, y - 5);

    ctx.fillStyle = "#334155";
    ctx.font = "12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textBaseline = "top";
    ctx.fillText(cat, x + barW / 2, pad.top + plotH + 10);
  });

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("Statement Count by Sentiment", width / 2, 6);
  void totalCount;
}

function drawDonutChart(summaryMap, totalCount) {
  const canvas = document.getElementById("donutChartCanvas");
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 300;
  const height = 250;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("Sentiment Share (%)", width / 2, 6);

  const cx = width / 2;
  const cy = height / 2 - 4;
  const outerR = Math.min(width, height - 48) * 0.36;
  const innerR = outerR * 0.54;

  let startAngle = -Math.PI / 2;
  const nonZero = SENTIMENT_ORDER.filter((cat) => summaryMap[cat].Count > 0);

  if (nonZero.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.fillText("No Data", cx, cy);
    return;
  }

  for (const cat of nonZero) {
    const item = summaryMap[cat];
    const slice = (item.Count / totalCount) * Math.PI * 2;
    const endAngle = startAngle + slice;

    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, outerR, startAngle, endAngle);
    ctx.closePath();
    ctx.fillStyle = SENTIMENT_COLORS[cat];
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    const midAngle = startAngle + slice / 2;
    const pctR = (outerR + innerR) / 2;
    const px = cx + Math.cos(midAngle) * pctR;
    const py = cy + Math.sin(midAngle) * pctR;
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 10.5px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${item.Percentage.toFixed(1)}%`, px, py);

    startAngle = endAngle;
  }

  // Hollow center
  ctx.beginPath();
  ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();

  ctx.fillStyle = "#1e293b";
  ctx.font = "bold 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("Total", cx, cy - 8);
  ctx.font = "bold 15px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
  ctx.fillText(String(totalCount), cx, cy + 9);

  // Bottom legend (never clips on narrow canvases)
  const legendY = height - 16;
  const itemSpacing = width / SENTIMENT_ORDER.length;
  SENTIMENT_ORDER.forEach((cat, idx) => {
    const lx = itemSpacing * idx + itemSpacing / 2;
    ctx.fillStyle = SENTIMENT_COLORS[cat];
    ctx.fillRect(lx - 28, legendY - 4, 9, 9);
    ctx.fillStyle = "#334155";
    ctx.font = "11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(cat, lx - 16, legendY);
  });
}

function renderDashboard(highlightId = null) {
  const sampleRows = MODEL_BUNDLE.sample_reviews;
  const liveRows = loadLiveEntries();
  const allRows = [...sampleRows, ...liveRows];
  const summaryMap = computeSummary(allRows);
  const total = allRows.length;

  document.getElementById("kpiTotal").textContent = total;
  document.getElementById("kpiSubTotal").textContent =
    `${sampleRows.length} sample + ${liveRows.length} live • Sample Accuracy: ${MODEL_BUNDLE.sample_accuracy}%`;

  document.getElementById("kpiPosCount").textContent = summaryMap.Positive.Count;
  document.getElementById("kpiPosPct").textContent = `${summaryMap.Positive.Percentage}% of dataset`;
  document.getElementById("kpiNegCount").textContent = summaryMap.Negative.Count;
  document.getElementById("kpiNegPct").textContent = `${summaryMap.Negative.Percentage}% of dataset`;
  document.getElementById("kpiNeuCount").textContent = summaryMap.Neutral.Count;
  document.getElementById("kpiNeuPct").textContent = `${summaryMap.Neutral.Percentage}% of dataset`;

  document.getElementById("chartSubtitle").textContent =
    `Counts and percentages across all ${total} tracked statements`;
  document.getElementById("tableTitle").textContent =
    `(a)–(c) Sample Reviews Classification Table (${total} Statements)`;

  document.getElementById("pillALL").textContent = `All (${total})`;
  document.getElementById("pillPositive").textContent = `Positive (${summaryMap.Positive.Count})`;
  document.getElementById("pillNegative").textContent = `Negative (${summaryMap.Negative.Count})`;
  document.getElementById("pillNeutral").textContent = `Neutral (${summaryMap.Neutral.Count})`;

  const resetBtn = document.getElementById("resetLiveBtn");
  resetBtn.textContent = `Clear Live (${liveRows.length})`;
  resetBtn.disabled = liveRows.length === 0;

  // Render Verification Table
  const verifyBody = document.getElementById("verificationBody");
  verifyBody.innerHTML = MODEL_BUNDLE.verification
    .map(
      (row) => `
      <tr>
        <td>${row.test_id}</td>
        <td>${escapeHtml(row.statement)}</td>
        <td><span class="badge badge-${escapeHtml(row.expected)}">${escapeHtml(row.expected)}</span></td>
        <td><span class="badge badge-${escapeHtml(row.predicted)}">${escapeHtml(row.predicted)}</span></td>
        <td>${row.confidence}%</td>
        <td><span class="badge ${row.verified === "PASS" ? "badge-pass" : "badge-fail"}">${escapeHtml(row.verified)}</span></td>
      </tr>`
    )
    .join("");

  // Render Classification Table
  const tbody = document.querySelector("#reviewsTable tbody");
  tbody.innerHTML = allRows
    .map((row) => {
      const isLive = row.source === "Live";
      const isNew = highlightId !== null && row.id === highlightId;
      return `
        <tr data-sentiment="${escapeHtml(row.predicted_sentiment)}" data-source="${escapeHtml(row.source)}" class="${isNew ? "row-new" : ""}">
          <td>${escapeHtml(String(row.id))}</td>
          <td><span class="badge ${isLive ? "badge-live" : "badge-sample"}">${escapeHtml(row.source)}</span></td>
          <td>${escapeHtml(row.review_text)}</td>
          <td><span class="badge badge-${escapeHtml(row.predicted_sentiment)}">${escapeHtml(row.predicted_sentiment)}</span></td>
          <td>${row.confidence}%</td>
          <td>${
            isLive
              ? `<span style="color: var(--muted); font-size: 0.84rem;">Live Input</span>`
              : `<span class="badge badge-${escapeHtml(row.actual_sentiment)}">${escapeHtml(row.actual_sentiment)}</span>`
          }</td>
          <td>${
            isLive
              ? `<span class="badge badge-live" title="${escapeHtml(row.created_at || "")}">Tracked</span>`
              : `<span class="badge ${row.match ? "badge-pass" : "badge-fail"}">${row.match ? "Correct" : "Mismatch"}</span>`
          }</td>
        </tr>`;
    })
    .join("");

  applyFilters();
  drawBarChart(summaryMap, total);
  drawDonutChart(summaryMap, total);
}

function fillPreset(text) {
  document.getElementById("statementInput").value = text;
  analyzeStatement();
}

function analyzeStatement() {
  if (!MODEL_BUNDLE) return;
  const input = document.getElementById("statementInput");
  const errorBox = document.getElementById("predictError");
  const resultBox = document.getElementById("liveResult");
  const savedNote = document.getElementById("liveSavedNote");
  const text = input.value.trim();

  errorBox.style.display = "none";
  if (!text) {
    errorBox.textContent = "Please enter a statement to classify.";
    errorBox.style.display = "block";
    return;
  }

  const pred = predictSentiment(text);

  const badge = document.getElementById("liveBadge");
  badge.textContent = pred.predicted_sentiment;
  badge.className = "badge badge-" + pred.predicted_sentiment;

  document.getElementById("liveConfidence").textContent = pred.confidence.toFixed(2);
  document.getElementById("barPos").style.width = pred.prob_positive + "%";
  document.getElementById("pctPos").textContent = pred.prob_positive.toFixed(1) + "%";
  document.getElementById("barNeg").style.width = pred.prob_negative + "%";
  document.getElementById("pctNeg").textContent = pred.prob_negative.toFixed(1) + "%";
  document.getElementById("barNeu").style.width = pred.prob_neutral + "%";
  document.getElementById("pctNeu").textContent = pred.prob_neutral.toFixed(1) + "%";

  const liveRows = loadLiveEntries();
  const maxSampleId = MODEL_BUNDLE.sample_reviews.reduce((m, r) => Math.max(m, r.id), 0);
  const maxLiveId = liveRows.reduce((m, r) => Math.max(m, r.id), 0);
  const nextId = Math.max(maxSampleId, maxLiveId) + 1;

  const entry = {
    id: nextId,
    source: "Live",
    review_text: text,
    predicted_sentiment: pred.predicted_sentiment,
    confidence: pred.confidence,
    prob_positive: pred.prob_positive,
    prob_negative: pred.prob_negative,
    prob_neutral: pred.prob_neutral,
    actual_sentiment: "Live Input",
    match: null,
    created_at: new Date().toLocaleString(),
  };

  liveRows.push(entry);
  saveLiveEntries(liveRows);

  savedNote.textContent =
    `Saved as ID #${entry.id} — added to the classification table and updated summary statistics & chart.`;
  resultBox.classList.add("visible");

  renderDashboard(entry.id);
}

function resetLiveEntries() {
  localStorage.removeItem(STORAGE_KEY);
  document.getElementById("liveResult").classList.remove("visible");
  renderDashboard();
}

function setFilter(sentiment, el) {
  ACTIVE_SENTIMENT = sentiment;
  document.querySelectorAll(".filter-pill").forEach((pill) => pill.classList.remove("active"));
  el.classList.add("active");
  applyFilters();
}

function applyFilters() {
  const query = document.getElementById("searchInput").value.trim().toLowerCase();
  const rows = document.querySelectorAll("#reviewsTable tbody tr");
  rows.forEach((row) => {
    const rowSentiment = row.getAttribute("data-sentiment");
    const rowText = row.textContent.toLowerCase();
    const matchesSentiment = ACTIVE_SENTIMENT === "ALL" || rowSentiment === ACTIVE_SENTIMENT;
    const matchesQuery = !query || rowText.includes(query);
    row.style.display = matchesSentiment && matchesQuery ? "" : "none";
  });
}

async function initApp() {
  try {
    const resp = await fetch("./model_data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    MODEL_BUNDLE = await resp.json();
    renderDashboard();
  } catch (err) {
    const errorBox = document.getElementById("predictError");
    errorBox.textContent = `Failed to load model bundle: ${err.message}`;
    errorBox.style.display = "block";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initApp();
  document.getElementById("statementInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      analyzeStatement();
    }
  });
  window.addEventListener("resize", () => {
    if (MODEL_BUNDLE) {
      const allRows = [...MODEL_BUNDLE.sample_reviews, ...loadLiveEntries()];
      const summaryMap = computeSummary(allRows);
      drawBarChart(summaryMap, allRows.length);
      drawDonutChart(summaryMap, allRows.length);
    }
  });
});
