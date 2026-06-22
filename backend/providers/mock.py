"""Realistic synthetic data provider.

Builds a self-consistent football universe so the entire app runs end-to-end
with no API keys: latent team strengths drive simulated match history (which
the Dixon-Coles model then *actually fits*), upcoming fixtures, corner/card
rates, player rosters, and bookmaker odds. Odds are generated from the true
probabilities with per-book noise and an overround, so genuine (if synthetic)
value discrepancies exist for the engine to find.

Everything is deterministic per team/league so repeated calls are stable.
"""
from __future__ import annotations

import zlib
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np

from ..models.dixon_coles import build_score_matrix
from ..models import goal_markets as gm
from .base import Provider

HOME_ADV = 0.26
RHO = -0.06

LEAGUES = [
    {"id": 39, "name": "Premier League", "country": "England",
     "teams": ["Arsenal", "Aston Villa", "Brighton", "Chelsea", "Crystal Palace",
               "Everton", "Fulham", "Liverpool", "Manchester City", "Manchester Utd",
               "Newcastle", "Tottenham", "West Ham", "Wolves"]},
    {"id": 140, "name": "La Liga", "country": "Spain",
     "teams": ["Athletic Club", "Atletico Madrid", "Barcelona", "Real Betis",
               "Celta Vigo", "Getafe", "Girona", "Real Madrid", "Mallorca",
               "Osasuna", "Sevilla", "Real Sociedad", "Valencia", "Villarreal"]},
    {"id": 135, "name": "Serie A", "country": "Italy",
     "teams": ["Atalanta", "Bologna", "Fiorentina", "Genoa", "Inter", "Juventus",
               "Lazio", "Milan", "Napoli", "Roma", "Torino", "Udinese"]},
    {"id": 78, "name": "Bundesliga", "country": "Germany",
     "teams": ["Bayer Leverkusen", "Bayern Munich", "Dortmund", "Eintracht Frankfurt",
               "Freiburg", "Hoffenheim", "RB Leipzig", "Stuttgart", "Union Berlin",
               "Werder Bremen", "Wolfsburg", "Mainz"]},
]

FIRST_NAMES = ["Leo", "Marc", "Tom", "Luka", "Kai", "Bruno", "Diego", "Erik", "Sam",
               "Theo", "Ivan", "Noah", "Felix", "Omar", "Jude", "Cole", "Raul", "Nico"]
LAST = ["Silva", "Becker", "Rossi", "Martin", "Haaland", "Vargas", "Keita", "Olsen",
        "Costa", "Walker", "Novak", "Mendes", "Fischer", "Khan", "Bellini", "Sterling"]
POSITIONS = [("FW", 1.0), ("FW", 0.9), ("MID", 0.7), ("MID", 0.6), ("MID", 0.55),
             ("DEF", 0.3), ("DEF", 0.28)]


def _seed(*parts) -> int:
    return zlib.crc32(("|".join(str(p) for p in parts)).encode()) & 0xFFFFFFFF


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(_seed(*parts))


class MockProvider(Provider):
    name = "mock"
    live = False

    # ── league / team latent strengths ─────────────────────────────────
    def _league(self, league_id: int) -> dict:
        for lg in LEAGUES:
            if lg["id"] == league_id:
                return lg
        return LEAGUES[0]

    def _latent(self, team: str) -> dict:
        r = _rng("latent", team)
        attack = float(r.normal(0.0, 0.33))
        defence = float(r.normal(0.0, 0.28))
        return {
            "attack": attack,
            "defence": defence,
            "corners_for": float(np.clip(5.2 + attack * 2.6 + r.normal(0, 0.5), 3.6, 7.6)),
            "corners_against": float(np.clip(5.2 - defence * 2.6 + r.normal(0, 0.5), 3.6, 7.6)),
            "cards_for": float(np.clip(1.9 + r.normal(0, 0.4), 1.0, 3.2)),
            "cards_against": float(np.clip(1.9 + r.normal(0, 0.4), 1.0, 3.2)),
        }

    # ── public Provider API ─────────────────────────────────────────────
    def list_leagues(self) -> List[dict]:
        return [{"id": lg["id"], "name": lg["name"], "country": lg["country"]} for lg in LEAGUES]

    def history(self, league_id: int) -> List[dict]:
        lg = self._league(league_id)
        teams = lg["teams"]
        lat = {t: self._latent(t) for t in teams}
        matches: List[dict] = []
        base = datetime.now(timezone.utc) - timedelta(days=300)
        day = 0
        # two rounds of a double round-robin -> ~2 games per ordered pair so the
        # Dixon-Coles fit has enough signal to estimate ratings stably.
        for rnd in range(2):
            for home in teams:
                for away in teams:
                    if home == away:
                        continue
                    r = _rng("hist", league_id, rnd, home, away)
                    lam = np.exp(lat[home]["attack"] - lat[away]["defence"] + HOME_ADV)
                    mu = np.exp(lat[away]["attack"] - lat[home]["defence"])
                    hg = int(r.poisson(np.clip(lam, 0.05, 8)))
                    ag = int(r.poisson(np.clip(mu, 0.05, 8)))
                    date = base + timedelta(days=day % 295, hours=int(r.integers(0, 23)))
                    matches.append({
                        "home": home, "away": away,
                        "home_goals": hg, "away_goals": ag,
                        "date": date.isoformat(),
                    })
                    day += 1
        return matches

    def team_rates(self, league_id: int) -> Dict[str, dict]:
        lg = self._league(league_id)
        out = {}
        for t in lg["teams"]:
            l = self._latent(t)
            out[t] = {
                "corners_for": l["corners_for"],
                "corners_against": l["corners_against"],
                "cards_for": l["cards_for"],
                "cards_against": l["cards_against"],
            }
        return out

    def list_fixtures(self, league_id: int, days_ahead: int = 7) -> List[dict]:
        lg = self._league(league_id)
        teams = list(lg["teams"])
        today = datetime.now(timezone.utc).date()
        r = _rng("fixtures", league_id, today.isoformat())
        order = list(r.permutation(len(teams)))
        fixtures = []
        # pair teams up into a single matchday spread over the window
        pairs = [(order[i], order[i + 1]) for i in range(0, len(order) - 1, 2)]
        for n, (hi, ai) in enumerate(pairs):
            home, away = teams[hi], teams[ai]
            kickoff = datetime.combine(
                today + timedelta(days=(n % max(days_ahead, 1))),
                datetime.min.time(), tzinfo=timezone.utc,
            ) + timedelta(hours=14 + (n % 3) * 2)
            fixtures.append({
                "id": _seed("fx", league_id, home, away),
                "league_id": league_id,
                "league": lg["name"],
                "home": home,
                "away": away,
                "kickoff": kickoff.isoformat(),
                "status": "scheduled",
            })
        return fixtures

    def players(self, league_id: int, team: str) -> List[dict]:
        l = self._latent(team)
        attack_scale = float(np.exp(l["attack"]))
        roster = []
        for i, (pos, weight) in enumerate(POSITIONS):
            r = _rng("player", team, i)
            fn = FIRST_NAMES[int(r.integers(0, len(FIRST_NAMES)))]
            ln = LAST[int(r.integers(0, len(LAST)))]
            base_shots = (1.4 if pos == "FW" else 0.9 if pos == "MID" else 0.4)
            roster.append({
                "name": f"{fn} {ln}",
                "team": team,
                "position": pos,
                "minutes_per_game": float(np.clip(r.normal(82, 8), 55, 90)),
                "shots_p90": float(np.clip(base_shots * weight * attack_scale * r.normal(1, 0.15), 0.2, 5)),
                "sot_p90": float(np.clip(base_shots * weight * attack_scale * 0.42 * r.normal(1, 0.15), 0.1, 2.5)),
                "goals_p90": float(np.clip(0.5 * weight * attack_scale * r.normal(1, 0.2), 0.02, 1.2)),
                "assists_p90": float(np.clip(0.28 * weight * r.normal(1, 0.2), 0.02, 0.8)),
                "cards_p90": float(np.clip(r.normal(0.27, 0.08), 0.05, 0.7)),
            })
        return roster

    # ── odds generation ─────────────────────────────────────────────────
    def odds(self, fixture: dict) -> Optional[dict]:
        home, away = fixture["home"], fixture["away"]
        lh = self._latent(home)
        la = self._latent(away)
        lam = float(np.clip(np.exp(lh["attack"] - la["defence"] + HOME_ADV), 0.1, 6))
        mu = float(np.clip(np.exp(la["attack"] - lh["defence"]), 0.1, 6))
        m = build_score_matrix(lam, mu, RHO, 10)

        groups = self._true_prob_groups(m, lam, mu, fixture)

        books = ["BetExchange", "OddsKing", "GoalLine", "PunterPro"]
        bookmakers = []
        for bi, book in enumerate(books):
            margin = 0.04 + 0.012 * bi
            rng = _rng("odds", fixture["id"], book)
            markets = self._book_markets(groups, margin, rng)
            markets["players"] = self._player_odds(fixture, lam, mu, margin, rng)
            bookmakers.append({"name": book, "markets": markets})
        return {"fixture_id": fixture["id"], "bookmakers": bookmakers}

    def _player_odds(self, fixture: dict, lam: float, mu: float, margin: float, rng) -> dict:
        from ..models import player_props as pp

        def price_two_way(p_over: float) -> dict:
            p_over = float(np.clip(p_over * float(np.exp(rng.normal(0, 0.07))), 1e-3, 0.999))
            p_under = 1.0 - p_over
            return {
                "Over": round(1.0 / min(p_over * (1 + margin), 0.985), 2),
                "Under": round(1.0 / min(p_under * (1 + margin), 0.985), 2),
            }

        def price_yes_no(p_yes: float) -> dict:
            p_yes = float(np.clip(p_yes * float(np.exp(rng.normal(0, 0.07))), 1e-3, 0.97))
            p_no = 1.0 - p_yes
            return {
                "Yes": round(1.0 / min(p_yes * (1 + margin), 0.985), 2),
                "No": round(1.0 / min(p_no * (1 + margin), 0.985), 2),
            }

        out: dict = {}
        for team, ctx_goals in ((fixture["home"], lam), (fixture["away"], mu)):
            roster = self.players(fixture["league_id"], team)
            roster.sort(key=lambda p: p["shots_p90"], reverse=True)
            attack_ctx = float(np.clip(ctx_goals / 1.35, 0.6, 1.8))
            for pl in roster[:4]:
                lines = pp.player_prop_lines(pp.PlayerRates(**pl), attack_context=attack_ctx)
                out[pl["name"]] = {
                    "team": team,
                    "shots_on_target": {ln: price_two_way(p) for ln, p in lines["sot_over"].items()},
                    "shots": {ln: price_two_way(lines["shots_over"][ln]) for ln in ("1.5", "2.5")},
                    "anytime_goal": price_yes_no(lines["anytime_goal"]),
                    "to_be_carded": price_yes_no(lines["to_be_carded"]),
                }
        return out

    def _true_prob_groups(self, m, lam, mu, fixture) -> dict:
        r = gm.result_1x2(m)
        dc = gm.double_chance(m)
        dnb = gm.draw_no_bet(m)
        bt = gm.btts(m)
        oe = gm.odd_even_goals(m)
        tot = gm.totals(m, [1.5, 2.5, 3.5])
        ah = gm.asian_handicap(m, [-1.0, -0.5, 0.0, 0.5, 1.0])

        groups = {
            "h2h": {"two_way": False, "sel": {"Home": r["home"], "Draw": r["draw"], "Away": r["away"]}},
            "double_chance": {"two_way": False, "sel": {
                "Home or Draw": dc["home_or_draw"], "Away or Draw": dc["away_or_draw"],
                "Home or Away": dc["home_or_away"]}, "no_devig": True},
            "dnb": {"two_way": True, "sel": {"Home": dnb["home"], "Away": dnb["away"]}},
            "btts": {"two_way": True, "sel": {"Yes": bt["yes"], "No": bt["no"]}},
            "odd_even": {"two_way": True, "sel": {"Odd": oe["odd"], "Even": oe["even"]}},
        }
        groups["totals"] = {ln: {"two_way": True, "sel": {"Over": v["over"], "Under": v["under"]}}
                            for ln, v in tot.items()}
        groups["asian_handicap"] = {ln: {"two_way": True, "sel": {"Home": v["home"], "Away": v["away"]}}
                                    for ln, v in ah.items()}

        # corners & cards (team-rate driven, modelled in counts but priced here too)
        from ..models import counts as ct
        tr = self.team_rates(fixture["league_id"])
        hr = ct.TeamCountRates(**tr[fixture["home"]])
        ar = ct.TeamCountRates(**tr[fixture["away"]])
        cexp = ct.expected_match_corners(hr, ar)
        kexp = ct.expected_match_cards(hr, ar)
        cmk = ct.corner_markets(cexp, [8.5, 9.5, 10.5, 11.5])
        kmk = ct.card_markets(kexp, lines=[2.5, 3.5, 4.5])
        groups["corners_totals"] = {ln: {"two_way": True, "sel": {"Over": v["over"], "Under": v["under"]}}
                                    for ln, v in cmk["totals"].items()}
        groups["cards_totals"] = {ln: {"two_way": True, "sel": {"Over": v["over"], "Under": v["under"]}}
                                  for ln, v in kmk["totals"].items()}
        return groups

    def _book_markets(self, groups: dict, margin: float, rng) -> dict:
        def price(sel: dict, two_way: bool, no_devig: bool = False) -> dict:
            # perturb true probs then add overround
            probs = {k: max(v, 1e-4) * float(np.exp(rng.normal(0, 0.06))) for k, v in sel.items()}
            if not no_devig:
                s = sum(probs.values())
                if s > 0:
                    probs = {k: v / s for k, v in probs.items()}
            out = {}
            for k, p in probs.items():
                implied = min(p * (1 + margin), 0.985)
                out[k] = round(1.0 / max(implied, 1e-3), 2)
            return out

        markets: dict = {}
        for key in ("h2h", "double_chance", "dnb", "btts", "odd_even"):
            g = groups[key]
            markets[key] = price(g["sel"], g["two_way"], g.get("no_devig", False))
        for key in ("totals", "asian_handicap", "corners_totals", "cards_totals"):
            markets[key] = {ln: price(g["sel"], g["two_way"]) for ln, g in groups[key].items()}
        return markets


mock_provider = MockProvider()
