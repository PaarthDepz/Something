# ⚽ Football Bet Builder

A robust football betting analysis tool. It models the statistical probability of
match outcomes with a **Dixon-Coles bivariate Poisson** engine, prices a wide range
of markets, pulls **live odds**, and ranks bets by **value** (edge, expected value,
risk:reward) with **Kelly-based staking**.

It runs **fully end-to-end with zero API keys** using a realistic synthetic data
engine (demo mode), and flips to live data when you add keys.

---

## What it models

| Group | Markets |
|-------|---------|
| **Result & goals** | 1X2, Double Chance, Draw No Bet, Over/Under goals, BTTS, Odd/Even, Correct Score |
| **Asian Handicap** | Whole, half and quarter lines (with push handling) |
| **Corners** | Match & team totals (Poisson) |
| **Cards** | Match & team totals (negative-binomial for over-dispersion) |
| **Player props** | Shots, shots on target, anytime goal, to be carded |

### Modelling approach
- **Goals:** Dixon-Coles — each team gets attack/defence ratings + shared home
  advantage, fit by **time-decayed maximum likelihood**, with the low-score
  correlation correction (`rho`). A score matrix derived from the fitted expected
  goals drives every goals-based market.
- **Corners/cards:** team for/against rates blended with league baselines →
  Poisson / negative-binomial count models.
- **Player props:** per-90 rates scaled by expected minutes and match context
  (team attacking strength from the goals model) → Poisson event models.

### Value engine
For every selection: implied probability → de-vig the book → **edge** =
`model − fair`, **EV** = `p·(odds−1) − (1−p)`, **risk:reward**, and a
**fractional-Kelly** stake on the offered odds. Bets clearing the edge/EV
thresholds are flagged and ranked. Best odds are shopped across all bookmakers.

---

## Quick start

```bash
pip install -r requirements.txt
python run.py
# open http://localhost:8000
```

That's it — it runs in **demo mode** with synthetic-but-consistent data.

### Going live
Copy `.env.example` to `.env` and add keys:

- **Stats/fixtures:** [API-Football via RapidAPI](https://rapidapi.com/api-sports/api/api-football) (free tier ~100 req/day)
- **Live odds:** [The Odds API](https://the-odds-api.com) (free tier 500 req/month)

```bash
cp .env.example .env
# fill API_FOOTBALL_KEY and ODDS_API_KEY, then:
python run.py
```

`DATA_MODE=auto` (default) uses live data where keys exist and falls back to the
synthetic engine per-slice, so the app never hard-fails. The dashboard badge shows
which sources are actually in use.

---

## 📱 Using it from a phone (iPhone/Android)

A phone can't run the Python server itself — it just runs the **browser**. So the
app lives on a computer or a free cloud host, and you open its web address in
Safari/Chrome on your phone. Two easy options:

### Option A — Free cloud host (recommended, works from anywhere)
This gives you a permanent link you can open on your iPhone, even on cellular.

1. Make sure this repo is on your GitHub (it is).
2. Go to **[render.com](https://render.com)** and sign in with GitHub (free).
3. Click **New → Blueprint**, pick this repo, and confirm. Render reads
   `render.yaml` and builds it automatically.
4. After a few minutes you get a URL like `https://football-bet-builder.onrender.com`.
5. Open that URL in **Safari on your iPhone**. Tap the **Share → Add to Home
   Screen** to use it like an app.

It starts in demo mode. To use live data, open the service's **Environment** tab
in Render and add `API_FOOTBALL_KEY` and `ODDS_API_KEY`, then redeploy.
(Note: the free plan sleeps when idle and takes ~30s to wake on first open.)

### Option B — Run on your own computer, open from your phone on the same Wi-Fi
1. On a Mac/PC on the same Wi-Fi as your phone:
   ```bash
   pip install -r requirements.txt
   python run.py
   ```
2. Find that computer's local IP (Mac: System Settings → Wi-Fi → Details; it
   looks like `192.168.x.x`).
3. On your iPhone's Safari, go to `http://192.168.x.x:8000`.

The computer has to stay on and awake. This only works while both devices are on
the same network.

---

## API

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | Status + data provenance |
| `GET /api/leagues` | Supported leagues |
| `GET /api/leagues/{id}/fixtures` | Upcoming fixtures |
| `GET /api/fixtures/{id}/analysis?bankroll=1000` | Full model + odds + value for one fixture |
| `GET /api/leagues/{id}/value?max_fixtures=12` | Ranked value bets across a slate |

---

## Project layout

```
backend/
  config.py              # env-driven settings
  main.py                # FastAPI app + routes
  models/
    dixon_coles.py       # goals model (fit + score matrix)
    goal_markets.py      # 1X2, totals, BTTS, Asian handicap, correct score…
    counts.py            # corners & cards
    player_props.py      # player markets
    poisson_utils.py     # shared pmf helpers
  engine/
    value.py             # edge, EV, risk:reward, Kelly, confidence
    builder.py           # ties models + odds → ranked recommendations
  providers/
    mock.py              # synthetic universe (history, fixtures, odds)
    api_football.py      # live stats adapter
    odds_api.py          # live odds adapter
    datahub.py           # live-first orchestration + caching + provenance
frontend/                # dashboard (vanilla JS, no build step)
run.py                   # entry point
```

## Configuration knobs (`.env`)

`DC_TIME_DECAY`, `DC_MAX_GOALS`, `MIN_EDGE`, `MIN_EV`, `KELLY_FRACTION`,
`BANKROLL`, `CACHE_TTL`, `DATA_MODE`.

---

## Responsible use
This is a research/education tool producing **statistical estimates, not
guarantees**. Models can be wrong, synthetic data is not real, and no edge
survives unlimited variance. Never stake more than you can afford to lose.
