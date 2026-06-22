"""Dixon-Coles bivariate Poisson model for match goals.

The model assigns each team an *attack* and *defence* rating plus a shared
home-advantage term. Expected goals for a fixture are::

    lambda_home = exp(attack_home - defence_away + home_adv)
    lambda_away = exp(attack_away - defence_home)

Low-scoring correlations (0-0, 1-0, 0-1, 1-1) are corrected with the
Dixon-Coles ``tau`` adjustment governed by ``rho``. Ratings are fit by
weighted maximum likelihood with exponential time-decay so recent matches
count for more. A score matrix derived from the fitted lambdas drives every
goals-based market (1X2, totals, BTTS, Asian handicap, correct score).

Reference: Dixon & Coles (1997), "Modelling Association Football Scores and
Inefficiencies in the Football Betting Market".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


@dataclass
class DixonColesModel:
    """Fitted goals model. Use :meth:`fit` or :meth:`from_strengths`."""

    teams: List[str] = field(default_factory=list)
    attack: Dict[str, float] = field(default_factory=dict)
    defence: Dict[str, float] = field(default_factory=dict)
    home_adv: float = 0.25
    rho: float = -0.05
    base_rate: float = 0.0
    fitted: bool = False
    n_matches: int = 0

    # ── Construction ────────────────────────────────────────────────────
    @classmethod
    def from_strengths(
        cls,
        attack: Dict[str, float],
        defence: Dict[str, float],
        home_adv: float = 0.25,
        rho: float = -0.05,
    ) -> "DixonColesModel":
        """Build directly from precomputed ratings (e.g. form-derived)."""
        teams = sorted(set(attack) | set(defence))
        return cls(
            teams=teams,
            attack={t: attack.get(t, 0.0) for t in teams},
            defence={t: defence.get(t, 0.0) for t in teams},
            home_adv=home_adv,
            rho=rho,
            fitted=True,
        )

    @classmethod
    def fit(
        cls,
        matches: List[dict],
        time_decay: float = 0.0045,
        ref_date: Optional[datetime] = None,
        reg: float = 0.025,
    ) -> "DixonColesModel":
        """Fit ratings from historical matches.

        Each match dict needs: ``home``, ``away``, ``home_goals``,
        ``away_goals`` and optionally ``date`` (ISO string or datetime) used
        for exponential time-decay weighting. ``reg`` is an L2 (ridge) penalty
        on the attack/defence ratings that shrinks them toward the league
        average, preventing overfit extremes on limited samples.
        """
        matches = [m for m in matches if m.get("home") and m.get("away")]
        if len(matches) < 8:
            raise ValueError("Not enough matches to fit Dixon-Coles")

        teams = sorted({m["home"] for m in matches} | {m["away"] for m in matches})
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        ref = ref_date or datetime.now(timezone.utc)
        hi = np.array([idx[m["home"]] for m in matches])
        ai = np.array([idx[m["away"]] for m in matches])
        hg = np.array([int(m["home_goals"]) for m in matches])
        ag = np.array([int(m["away_goals"]) for m in matches])
        weights = np.array([_decay_weight(m.get("date"), ref, time_decay) for m in matches])

        # params: [attack(n), defence(n), home_adv, rho]
        x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25], [-0.05]])

        def unpack(p):
            return p[:n], p[n : 2 * n], p[2 * n], p[2 * n + 1]

        def neg_log_lik(p):
            atk, dfc, home_adv, rho = unpack(p)
            rho = float(np.clip(rho, -0.2, 0.2))
            lam = np.exp(atk[hi] - dfc[ai] + home_adv)
            mu = np.exp(atk[ai] - dfc[hi])
            lam = np.clip(lam, 1e-6, 25)
            mu = np.clip(mu, 1e-6, 25)
            ll = poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu)
            tau = np.array(
                [_tau(int(a), int(b), float(l), float(m), rho) for a, b, l, m in zip(hg, ag, lam, mu)]
            )
            tau = np.clip(tau, 1e-6, None)
            ll = ll + np.log(tau)
            penalty = reg * (np.sum(atk ** 2) + np.sum(dfc ** 2))
            return -np.sum(weights * ll) + penalty

        # constraint: mean attack rating = 0 for identifiability
        constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:n])}]
        res = minimize(
            neg_log_lik,
            x0,
            method="SLSQP",
            constraints=constraints,
            options={"maxiter": 250, "ftol": 1e-6},
        )

        atk, dfc, home_adv, rho = unpack(res.x)
        return cls(
            teams=teams,
            attack={t: float(atk[i]) for t, i in idx.items()},
            defence={t: float(dfc[i]) for t, i in idx.items()},
            home_adv=float(home_adv),
            rho=float(np.clip(rho, -0.2, 0.2)),
            fitted=True,
            n_matches=len(matches),
        )

    # ── Prediction ──────────────────────────────────────────────────────
    def expected_goals(self, home: str, away: str) -> Tuple[float, float]:
        """Return (lambda_home, lambda_away). Unknown teams default to league avg."""
        ah = self.attack.get(home, 0.0)
        aa = self.attack.get(away, 0.0)
        dh = self.defence.get(home, 0.0)
        da = self.defence.get(away, 0.0)
        lam = float(np.exp(ah - da + self.home_adv))
        mu = float(np.exp(aa - dh))
        return float(np.clip(lam, 0.05, 8.0)), float(np.clip(mu, 0.05, 8.0))

    def score_matrix(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        lam, mu = self.expected_goals(home, away)
        return build_score_matrix(lam, mu, self.rho, max_goals)


def _decay_weight(date, ref: datetime, time_decay: float) -> float:
    if not date:
        return 1.0
    try:
        if isinstance(date, str):
            d = datetime.fromisoformat(date.replace("Z", "+00:00"))
        else:
            d = date
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        days = max((ref - d).total_seconds() / 86400.0, 0.0)
        return float(np.exp(-time_decay * days))
    except Exception:
        return 1.0


def build_score_matrix(lam: float, mu: float, rho: float, max_goals: int = 10) -> np.ndarray:
    """Joint P(home=x, away=y) matrix with Dixon-Coles low-score correction."""
    ks = np.arange(0, max_goals + 1)
    home = poisson.pmf(ks, lam)
    away = poisson.pmf(ks, mu)
    m = np.outer(home, away)
    for x in (0, 1):
        for y in (0, 1):
            m[x, y] *= _tau(x, y, lam, mu, rho)
    total = m.sum()
    if total > 0:
        m /= total
    return m
