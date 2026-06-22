"""Per-fixture analysis: model every market, match to best odds, rank value.

``analyze_fixture`` produces the full pricing for a fixture across all markets
and a ranked list of value bets. ``scan_value`` runs the same across many
fixtures and returns the best opportunities league-wide.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from ..config import settings
from ..models import counts as ct
from ..models import goal_markets as gm
from ..models import player_props as pp
from ..models.dixon_coles import build_score_matrix
from ..providers.datahub import datahub
from .value import ValueBet, devig, evaluate_selection

LEAGUE_AVG_TEAM_GOALS = 1.35
_PLAYER_FIELDS = ("name", "team", "position", "minutes_per_game", "shots_p90",
                  "sot_p90", "goals_p90", "assists_p90", "cards_p90")


def _best_odds(bookmakers: List[dict], getter: Callable[[dict], Optional[dict]]) -> Dict[str, tuple]:
    """For one market, return {selection: (best_decimal_odds, bookmaker)}."""
    best: Dict[str, tuple] = {}
    for bk in bookmakers:
        sub = getter(bk.get("markets", {}))
        if not sub:
            continue
        for sel, o in sub.items():
            if not o or o <= 1.0:
                continue
            if sel not in best or o > best[sel][0]:
                best[sel] = (o, bk.get("name", "book"))
    return best


def _line_getter(market: str, line: str) -> Callable[[dict], Optional[dict]]:
    return lambda mk: mk.get(market, {}).get(line)


def _player_getter(name: str, market: str, line: Optional[str] = None) -> Callable[[dict], Optional[dict]]:
    def g(mk):
        node = mk.get("players", {}).get(name, {}).get(market)
        if node is None:
            return None
        return node.get(line) if line is not None else node
    return g


def _build_specs(fixture: dict, model, lam: float, mu: float, m: np.ndarray) -> List[tuple]:
    """Return list of (market_label, can_devig, {selection: model_prob}, getter)."""
    specs: List[tuple] = []
    league_id = fixture["league_id"]
    home, away = fixture["home"], fixture["away"]

    # ── result / goals ──
    r = gm.result_1x2(m)
    specs.append(("Match Result", True, {"Home": r["home"], "Draw": r["draw"], "Away": r["away"]},
                  lambda mk: mk.get("h2h")))
    dc = gm.double_chance(m)
    specs.append(("Double Chance", False, {
        "Home or Draw": dc["home_or_draw"], "Away or Draw": dc["away_or_draw"],
        "Home or Away": dc["home_or_away"]}, lambda mk: mk.get("double_chance")))
    dnb = gm.draw_no_bet(m)
    specs.append(("Draw No Bet", True, {"Home": dnb["home"], "Away": dnb["away"]},
                  lambda mk: mk.get("dnb")))
    bt = gm.btts(m)
    specs.append(("Both Teams To Score", True, {"Yes": bt["yes"], "No": bt["no"]},
                  lambda mk: mk.get("btts")))
    oe = gm.odd_even_goals(m)
    specs.append(("Total Goals Odd/Even", True, {"Odd": oe["odd"], "Even": oe["even"]},
                  lambda mk: mk.get("odd_even")))
    for ln, v in gm.totals(m, [1.5, 2.5, 3.5]).items():
        specs.append((f"Over/Under {ln} Goals", True, {"Over": v["over"], "Under": v["under"]},
                      _line_getter("totals", ln)))
    for ln, v in gm.asian_handicap(m, [-1.0, -0.5, 0.0, 0.5, 1.0]).items():
        specs.append((f"Asian Handicap {ln} ({home})", True, {"Home": v["home"], "Away": v["away"]},
                      _line_getter("asian_handicap", ln)))

    # ── corners & cards ──
    rates = datahub.team_rates(league_id)
    if home in rates and away in rates:
        hr = ct.TeamCountRates(**rates[home])
        ar = ct.TeamCountRates(**rates[away])
        cmk = ct.corner_markets(ct.expected_match_corners(hr, ar), [8.5, 9.5, 10.5, 11.5])
        for ln, v in cmk["totals"].items():
            specs.append((f"Total Corners {ln}", True, {"Over": v["over"], "Under": v["under"]},
                          _line_getter("corners_totals", ln)))
        kmk = ct.card_markets(ct.expected_match_cards(hr, ar), lines=[2.5, 3.5, 4.5])
        for ln, v in kmk["totals"].items():
            specs.append((f"Total Cards {ln}", True, {"Over": v["over"], "Under": v["under"]},
                          _line_getter("cards_totals", ln)))

    # ── player props ──
    specs.extend(_player_specs(fixture, lam, mu))
    return specs


def _player_specs(fixture: dict, lam: float, mu: float) -> List[tuple]:
    specs: List[tuple] = []
    league_id = fixture["league_id"]
    odds = datahub.odds(fixture)
    # which players/markets are actually offered
    offered: Dict[str, dict] = {}
    for bk in odds.get("bookmakers", []):
        for name, pdata in bk.get("markets", {}).get("players", {}).items():
            offered.setdefault(name, pdata)
    if not offered:
        return specs

    roster = {p["name"]: p for p in
              datahub.players(league_id, fixture["home"]) + datahub.players(league_id, fixture["away"])}

    for name, pdata in offered.items():
        rates = roster.get(name)
        if not rates:
            continue
        team = pdata.get("team", fixture["home"])
        ctx_goals = lam if team == fixture["home"] else mu
        attack_ctx = float(np.clip(ctx_goals / LEAGUE_AVG_TEAM_GOALS, 0.6, 1.8))
        lines = pp.player_prop_lines(
            pp.PlayerRates(**{k: rates[k] for k in _PLAYER_FIELDS}), attack_context=attack_ctx)

        for ln, p_over in lines["sot_over"].items():
            specs.append((f"{name} Shots on Target", True,
                          {"Over": p_over, "Under": 1 - p_over},
                          _player_getter(name, "shots_on_target", ln)))
        for ln in ("1.5", "2.5"):
            p_over = lines["shots_over"].get(ln)
            if p_over is None:
                continue
            specs.append((f"{name} Shots", True, {"Over": p_over, "Under": 1 - p_over},
                          _player_getter(name, "shots", ln)))
        specs.append((f"{name} To Score", True,
                      {"Yes": lines["anytime_goal"], "No": 1 - lines["anytime_goal"]},
                      _player_getter(name, "anytime_goal")))
        specs.append((f"{name} To Be Carded", True,
                      {"Yes": lines["to_be_carded"], "No": 1 - lines["to_be_carded"]},
                      _player_getter(name, "to_be_carded")))
    return specs


def analyze_fixture(fixture: dict, bankroll: Optional[float] = None) -> dict:
    s = settings
    bankroll = bankroll if bankroll is not None else s.bankroll
    league_id = fixture["league_id"]
    model = datahub.goals_model(league_id)
    lam, mu = model.expected_goals(fixture["home"], fixture["away"])
    m = build_score_matrix(lam, mu, model.rho, s.dc_max_goals)
    odds = datahub.odds(fixture)
    books = odds.get("bookmakers", [])

    specs = _build_specs(fixture, model, lam, mu, m)

    markets_out: List[dict] = []
    value_bets: List[ValueBet] = []
    for label, can_devig, mprobs, getter in specs:
        best = _best_odds(books, getter)
        if not best:
            continue
        fair = devig({sel: o for sel, (o, _) in best.items()}) if can_devig else {}
        selections = []
        for sel, p in mprobs.items():
            if sel not in best:
                continue
            o, book = best[sel]
            vb = evaluate_selection(label, sel, float(p), float(o), book,
                                    fair.get(sel), kelly_frac=s.kelly_fraction,
                                    bankroll=bankroll, n_matches=model.n_matches,
                                    max_kelly=s.max_kelly)
            if vb is None:
                continue
            selections.append(vb.to_dict())
            if (vb.edge >= s.min_edge and vb.ev >= s.min_ev
                    and vb.model_prob >= s.min_prob and vb.book_odds <= s.max_odds):
                value_bets.append(vb)
        if selections:
            markets_out.append({"market": label, "selections": selections})

    # Rank by expected value (expected profit per unit). Longshot noise is
    # already removed by the prob-floor / odds-cap guardrails above.
    value_bets.sort(key=lambda v: (v.ev, v.edge), reverse=True)
    r = gm.result_1x2(m)

    return {
        "fixture": fixture,
        "model": {
            "expected_goals": {"home": round(lam, 2), "away": round(mu, 2),
                               "total": round(lam + mu, 2)},
            "result_probs": {k: round(v, 4) for k, v in r.items()},
            "top_scorelines": gm.correct_score(m, 6),
            "fitted_matches": model.n_matches,
            "rho": round(model.rho, 3),
        },
        "markets": markets_out,
        "value_bets": [vb.to_dict() for vb in value_bets],
        "data_sources": datahub.status(),
    }


def scan_value(league_id: int, max_fixtures: int = 12, bankroll: Optional[float] = None) -> dict:
    fixtures = datahub.list_fixtures(league_id)[:max_fixtures]
    all_value: List[dict] = []
    analyzed = []
    for fx in fixtures:
        try:
            res = analyze_fixture(fx, bankroll=bankroll)
        except Exception as exc:  # keep scanning even if one fixture errors
            analyzed.append({"fixture": fx, "error": str(exc)})
            continue
        for vb in res["value_bets"]:
            row = dict(vb)
            row["home"] = fx["home"]
            row["away"] = fx["away"]
            row["kickoff"] = fx["kickoff"]
            row["fixture_id"] = fx["id"]
            all_value.append(row)
        analyzed.append({
            "fixture_id": fx["id"], "home": fx["home"], "away": fx["away"],
            "kickoff": fx["kickoff"], "value_count": len(res["value_bets"]),
            "expected_goals": res["model"]["expected_goals"],
        })
    all_value.sort(key=lambda v: (v["ev"], v["edge"]), reverse=True)
    return {
        "league_id": league_id,
        "fixtures": analyzed,
        "value_bets": all_value,
        "data_sources": datahub.status(),
    }
