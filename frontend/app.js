"use strict";

const API = "";
const state = { leagueId: null, fixtures: [], activeFixture: null };

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, html) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html !== undefined) n.innerHTML = html;
  return n;
};
const fmtPct = (p) => (p * 100).toFixed(1) + "%";
const signed = (x) => (x >= 0 ? "+" : "") + x.toFixed(2);

async function getJSON(url) {
  const res = await fetch(API + url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

async function init() {
  try {
    const cfg = await getJSON("/api/config");
    renderBadge(cfg.data);
    $("#bankroll").value = cfg.bankroll;
    const { leagues } = await getJSON("/api/leagues");
    const sel = $("#league-select");
    leagues.forEach((lg) => {
      const o = el("option");
      o.value = lg.id;
      o.textContent = `${lg.name} (${lg.country})`;
      sel.appendChild(o);
    });
    state.leagueId = leagues[0]?.id;
    sel.value = state.leagueId;
    await loadFixtures();
  } catch (e) {
    $("#fixtures").innerHTML = `<div class="muted">Failed to load: ${e.message}</div>`;
  }
}

function renderBadge(data) {
  const badge = $("#data-badge");
  const live = data.stats_live || data.odds_live;
  badge.classList.toggle("live", live);
  const stats = data.stats_provider, odds = data.odds_provider;
  badge.textContent = live
    ? `LIVE · stats:${stats} · odds:${odds}`
    : `DEMO MODE · synthetic data (add API keys for live)`;
}

async function loadFixtures() {
  const wrap = $("#fixtures");
  wrap.innerHTML = `<div class="loading">Loading fixtures…</div>`;
  const { fixtures } = await getJSON(`/api/leagues/${state.leagueId}/fixtures`);
  state.fixtures = fixtures;
  wrap.innerHTML = "";
  if (!fixtures.length) { wrap.innerHTML = `<div class="muted">No upcoming fixtures.</div>`; return; }
  fixtures.forEach((fx) => {
    const card = el("div", "fixture");
    card.dataset.id = fx.id;
    const ko = new Date(fx.kickoff);
    card.appendChild(el("div", "teams", `${fx.home} <span class="muted">vs</span> ${fx.away}`));
    const meta = el("div", "meta");
    meta.appendChild(el("span", "", ko.toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" })));
    meta.appendChild(el("span", "pill", fx.league));
    card.appendChild(meta);
    card.addEventListener("click", () => selectFixture(fx, card));
    wrap.appendChild(card);
  });
}

async function selectFixture(fx, card) {
  document.querySelectorAll(".fixture").forEach((c) => c.classList.remove("active"));
  card.classList.add("active");
  state.activeFixture = fx;
  switchTab("analysis");
  const panel = $("#analysis");
  panel.innerHTML = `<div class="loading">Modelling ${fx.home} vs ${fx.away}…</div>`;
  try {
    const bankroll = $("#bankroll").value;
    const data = await getJSON(`/api/fixtures/${fx.id}/analysis?bankroll=${bankroll}`);
    renderAnalysis(data);
  } catch (e) {
    panel.innerHTML = `<div class="muted">Analysis failed: ${e.message}</div>`;
  }
}

function renderAnalysis(data) {
  const panel = $("#analysis");
  panel.innerHTML = "";
  const fx = data.fixture, mdl = data.model;
  panel.appendChild(el("h2", "", `${fx.home} vs ${fx.away}`));

  const grid = el("div", "summary-grid");
  const xg = mdl.expected_goals;
  grid.appendChild(stat("Expected goals", `${xg.home} – ${xg.away}`));
  grid.appendChild(stat("Total xG", xg.total));
  grid.appendChild(stat("Home / Draw / Away",
    `${fmtPct(mdl.result_probs.home)} / ${fmtPct(mdl.result_probs.draw)} / ${fmtPct(mdl.result_probs.away)}`));
  grid.appendChild(stat("Value bets found", data.value_bets.length));
  panel.appendChild(grid);

  const rp = mdl.result_probs;
  const bar = el("div", "bar");
  bar.appendChild(barSeg(rp.home, "#1f6feb"));
  bar.appendChild(barSeg(rp.draw, "#8b949e"));
  bar.appendChild(barSeg(rp.away, "#d29922"));
  panel.appendChild(bar);

  const sl = el("div", "scorelines");
  mdl.top_scorelines.forEach((s) =>
    sl.appendChild(el("span", "scoreline", `${s.score} · <b>${fmtPct(s.prob)}</b>`)));
  const slBlock = el("div", "market-block");
  slBlock.appendChild(el("h3", "", "Most likely scorelines"));
  slBlock.appendChild(sl);
  panel.appendChild(slBlock);

  if (data.value_bets.length) {
    const vb = el("div", "market-block");
    vb.appendChild(el("h3", "", "⭐ Value bets in this fixture"));
    vb.appendChild(valueTable(data.value_bets, false));
    panel.appendChild(vb);
  }

  const allBlock = el("div", "market-block");
  allBlock.appendChild(el("h3", "", "All markets (model price vs best book)"));
  allBlock.appendChild(marketsTable(data.markets));
  panel.appendChild(allBlock);
}

function stat(k, v) {
  const s = el("div", "stat");
  s.appendChild(el("div", "k", k));
  s.appendChild(el("div", "v", v));
  return s;
}
function barSeg(p, color) {
  const s = el("span");
  s.style.width = (p * 100).toFixed(1) + "%";
  s.style.background = color;
  return s;
}

function valueTable(rows, withMatch) {
  const t = el("table");
  const head = ["Market", "Selection", "Model", "Best odds", "Edge", "EV", "R:R", "Stake", "Rating"];
  if (withMatch) head.unshift("Match");
  const thead = el("thead");
  const tr = el("tr");
  head.forEach((h) => tr.appendChild(el("th", "", h)));
  thead.appendChild(tr);
  t.appendChild(thead);
  const tb = el("tbody");
  rows.forEach((r) => {
    const row = el("tr");
    if (withMatch) row.appendChild(el("td", "", `${r.home}<br><span class="book">vs ${r.away}</span>`));
    row.appendChild(el("td", "", r.market));
    row.appendChild(el("td", "", r.selection));
    row.appendChild(el("td", "", fmtPct(r.model_prob)));
    row.appendChild(el("td", "", `${r.book_odds}<br><span class="book">${r.bookmaker}</span>`));
    row.appendChild(el("td", "pos", "+" + r.edge_pct + "%"));
    row.appendChild(el("td", r.ev >= 0 ? "pos" : "neg", (r.ev >= 0 ? "+" : "") + r.ev_pct + "%"));
    row.appendChild(el("td", "", "1:" + r.risk_reward.toFixed(2)));
    row.appendChild(el("td", "", r.stake.toFixed(2)));
    row.appendChild(el("td", "", `<span class="tag ${r.rating}">${r.rating}</span>`));
    tb.appendChild(row);
  });
  t.appendChild(tb);
  return t;
}

function marketsTable(markets) {
  const t = el("table");
  const thead = el("thead");
  const tr = el("tr");
  ["Market", "Selection", "Model prob", "Fair odds", "Best odds", "Edge", "EV"].forEach((h) =>
    tr.appendChild(el("th", "", h)));
  thead.appendChild(tr);
  t.appendChild(thead);
  const tb = el("tbody");
  markets.forEach((mk) => {
    mk.selections.forEach((s, i) => {
      const row = el("tr");
      row.appendChild(el("td", "", i === 0 ? `<b>${mk.market}</b>` : ""));
      row.appendChild(el("td", "", s.selection));
      row.appendChild(el("td", "", fmtPct(s.model_prob)));
      row.appendChild(el("td", "", s.fair_odds));
      row.appendChild(el("td", "", `${s.book_odds} <span class="book">${s.bookmaker}</span>`));
      row.appendChild(el("td", s.edge >= 0 ? "pos" : "neg", (s.edge >= 0 ? "+" : "") + s.edge_pct + "%"));
      row.appendChild(el("td", s.ev >= 0 ? "pos" : "neg", (s.ev >= 0 ? "+" : "") + s.ev_pct + "%"));
      tb.appendChild(row);
    });
  });
  t.appendChild(tb);
  return t;
}

async function scan() {
  switchTab("value");
  const summary = $("#value-summary");
  const table = $("#value-table");
  summary.textContent = "Scanning fixtures and pricing every market…";
  table.innerHTML = `<div class="loading">Crunching Dixon-Coles + count models…</div>`;
  try {
    const bankroll = $("#bankroll").value;
    const maxF = $("#max-fixtures").value;
    const data = await getJSON(`/api/leagues/${state.leagueId}/value?max_fixtures=${maxF}&bankroll=${bankroll}`);
    renderBadge(data.data_sources);
    if (!data.value_bets.length) {
      summary.textContent = "No bets cleared the edge/EV thresholds in this slate.";
      table.innerHTML = "";
      return;
    }
    summary.innerHTML = `Found <b>${data.value_bets.length}</b> value selections across ${data.fixtures.length} fixtures, ranked by expected value.`;
    table.innerHTML = "";
    table.appendChild(valueTable(data.value_bets.slice(0, 60), true));
  } catch (e) {
    summary.textContent = "Scan failed: " + e.message;
    table.innerHTML = "";
  }
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
  $(`#tab-${name}`).classList.add("active");
}

document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => switchTab(t.dataset.tab)));
$("#league-select").addEventListener("change", (e) => {
  state.leagueId = parseInt(e.target.value, 10);
  loadFixtures();
});
$("#scan-btn").addEventListener("click", scan);

init();
