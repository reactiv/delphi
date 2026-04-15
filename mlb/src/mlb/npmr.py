"""
Nuclear Penalized Multinomial Regression (NPMR)

Implementation of Powers, Hastie & Tibshirani (2017):
"Nuclear Penalized Multinomial Regression with an Application to
Predicting At Bat Outcomes in Baseball"

Key idea: Multinomial logistic regression with batter/pitcher/stadium
identity features, penalised by the nuclear norm (sum of singular values)
of each coefficient sub-matrix. This encourages low-rank structure,
discovering latent skills (e.g. patience, trajectory, speed for batters).

Optimised via accelerated proximal gradient descent with SVD-based
soft-thresholding (proximal operator for nuclear norm).
"""

import numpy as np
from scipy.special import softmax
from typing import Optional


# ── PA outcome categories (9 classes, matching the paper) ──────────────
OUTCOME_CATEGORIES = ["K", "G", "F", "BB", "HBP", "1B", "2B", "3B", "HR"]

# Map raw PA result strings to the 9 categories
RESULT_MAP = {
    # Strikeout
    "Strikeout": "K", "Strikeout Looking": "K",
    "Strikeout Double Play": "K",
    # Groundout
    "Groundout": "G", "Forceout": "G", "GIDP": "G",
    "Fielders Choice": "G", "Fielders Choice Out": "G",
    "Double Play": "G", "Triple Play": "G",
    "Bunt Groundout": "G", "Sac Bunt": "G",
    # Flyout
    "Flyout": "F", "Lineout": "F", "Pop Out": "F",
    "Sac Fly": "F", "Sac Fly Double Play": "F",
    "Bunt Pop Out": "F", "Bunt Lineout": "F",
    # Walk
    "Walk": "BB", "Intent Walk": "BB",
    # Hit by pitch
    "Hit By Pitch": "HBP",
    # Hits
    "Single": "1B", "Double": "2B", "Triple": "3B",
    "Home Run": "HR",
    # Field error → treat as single (batter reached base)
    "Field Error": "1B",
}

K = len(OUTCOME_CATEGORIES)  # 9 classes


def _svd_soft_threshold(M: np.ndarray, threshold: float) -> np.ndarray:
    """Proximal operator for the nuclear norm: soft-threshold singular values."""
    if threshold <= 0:
        return M
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s_shrunk = np.maximum(s - threshold, 0.0)
    # Reconstruct with shrunk singular values
    return (U * s_shrunk[np.newaxis, :]) @ Vt


def _log_likelihood(eta: np.ndarray, Y: np.ndarray) -> float:
    """Multinomial negative log-likelihood (deviance / 2).

    eta: (n, K) linear predictors
    Y:   (n, K) one-hot encoded outcomes
    """
    # Numerically stable log-softmax
    log_probs = eta - np.logaddexp.reduce(eta, axis=1, keepdims=True)
    return -np.sum(Y * log_probs) / Y.shape[0]


class NPMR:
    """Nuclear Penalized Multinomial Regression.

    Parameters
    ----------
    lam_batter : float
        Nuclear norm penalty for batter coefficient sub-matrix.
    lam_pitcher : float
        Nuclear norm penalty for pitcher coefficient sub-matrix.
    lam_stadium : float
        Nuclear norm penalty for stadium coefficient sub-matrix.
    max_iter : int
        Maximum number of proximal gradient iterations.
    tol : float
        Convergence tolerance on relative change in objective.
    step_size : float
        Initial step size for proximal gradient (backtracked if needed).
    verbose : bool
        Print progress every 50 iterations.
    """

    def __init__(
        self,
        lam_batter: float = 0.01,
        lam_pitcher: float = 0.01,
        lam_stadium: float = 0.01,
        max_iter: int = 500,
        tol: float = 1e-6,
        step_size: float = 0.1,
        verbose: bool = False,
    ):
        self.lam_batter = lam_batter
        self.lam_pitcher = lam_pitcher
        self.lam_stadium = lam_stadium
        self.max_iter = max_iter
        self.tol = tol
        self.step_size = step_size
        self.verbose = verbose

        # Learned parameters
        self.alpha_ = None        # (K,) intercepts
        self.B_batter_ = None     # (n_batters, K)
        self.B_pitcher_ = None    # (n_pitchers, K)
        self.B_stadium_ = None    # (n_stadiums, K)
        self.zeta_ = None         # (K,) home-field coefficients
        self.theta_ = None        # (K,) opposite-hand coefficients

        # Index mappings
        self.batter_idx_ = None
        self.pitcher_idx_ = None
        self.stadium_idx_ = None

    def _build_indices(self, batter_ids, pitcher_ids, stadium_ids):
        """Build integer index mappings for categorical IDs."""
        unique_batters = np.unique(batter_ids)
        unique_pitchers = np.unique(pitcher_ids)
        unique_stadiums = np.unique(stadium_ids)

        self.batter_idx_ = {b: i for i, b in enumerate(unique_batters)}
        self.pitcher_idx_ = {p: i for i, p in enumerate(unique_pitchers)}
        self.stadium_idx_ = {s: i for i, s in enumerate(unique_stadiums)}

        self.n_batters_ = len(unique_batters)
        self.n_pitchers_ = len(unique_pitchers)
        self.n_stadiums_ = len(unique_stadiums)

    def _encode(self, batter_ids, pitcher_ids, stadium_ids):
        """Convert IDs to integer indices, using -1 for unseen."""
        b_idx = np.array([self.batter_idx_.get(b, -1) for b in batter_ids])
        p_idx = np.array([self.pitcher_idx_.get(p, -1) for p in pitcher_ids])
        s_idx = np.array([self.stadium_idx_.get(s, -1) for s in stadium_ids])
        return b_idx, p_idx, s_idx

    def _compute_eta(self, b_idx, p_idx, s_idx, is_home, is_opposite_hand,
                     alpha, B_b, B_p, B_s, zeta, theta):
        """Compute linear predictor eta_ik for each PA."""
        n = len(b_idx)
        eta = np.tile(alpha, (n, 1))  # (n, K) intercepts

        # Batter effects (unseen batters get 0)
        mask_b = b_idx >= 0
        eta[mask_b] += B_b[b_idx[mask_b]]

        # Pitcher effects
        mask_p = p_idx >= 0
        eta[mask_p] += B_p[p_idx[mask_p]]

        # Stadium effects
        mask_s = s_idx >= 0
        eta[mask_s] += B_s[s_idx[mask_s]]

        # Home field and opposite hand (unpenalised)
        eta += np.outer(is_home, zeta)
        eta += np.outer(is_opposite_hand, theta)

        return eta

    def _compute_gradient(self, eta, Y, b_idx, p_idx, s_idx, is_home, is_opposite_hand):
        """Compute gradient of NLL w.r.t. all parameters."""
        n = Y.shape[0]
        P = softmax(eta, axis=1)  # (n, K)
        residual = (Y - P) / n     # (n, K)

        # Intercept gradient
        grad_alpha = -residual.sum(axis=0)

        # Batter gradient: accumulate by batter index
        grad_B_b = np.zeros((self.n_batters_, K))
        mask_b = b_idx >= 0
        np.add.at(grad_B_b, b_idx[mask_b], -residual[mask_b])

        # Pitcher gradient
        grad_B_p = np.zeros((self.n_pitchers_, K))
        mask_p = p_idx >= 0
        np.add.at(grad_B_p, p_idx[mask_p], -residual[mask_p])

        # Stadium gradient
        grad_B_s = np.zeros((self.n_stadiums_, K))
        mask_s = s_idx >= 0
        np.add.at(grad_B_s, s_idx[mask_s], -residual[mask_s])

        # Home / opposite hand gradients
        grad_zeta = -(is_home[:, None] * residual).sum(axis=0)
        grad_theta = -(is_opposite_hand[:, None] * residual).sum(axis=0)

        return grad_alpha, grad_B_b, grad_B_p, grad_B_s, grad_zeta, grad_theta

    def fit(self, batter_ids, pitcher_ids, stadium_ids,
            is_home, is_opposite_hand, outcomes,
            min_pa_batter: int = 50, min_pa_pitcher: int = 30):
        """Fit NPMR via accelerated proximal gradient descent.

        Parameters
        ----------
        batter_ids : array-like of batter identifiers
        pitcher_ids : array-like of pitcher identifiers
        stadium_ids : array-like of stadium/venue identifiers
        is_home : binary array (1 if batter is on home team)
        is_opposite_hand : binary array (1 if batter/pitcher opposite hand)
        outcomes : array-like of outcome category strings (from OUTCOME_CATEGORIES)
        min_pa_batter : int, minimum PAs to keep batter as individual (else "replacement")
        min_pa_pitcher : int, minimum PAs to keep pitcher as individual
        """
        n = len(batter_ids)
        # Convert all IDs to strings for consistent indexing
        batter_ids = np.array([str(b) for b in batter_ids])
        pitcher_ids = np.array([str(p) for p in pitcher_ids])
        stadium_ids = np.array([str(s) for s in stadium_ids])
        is_home = np.asarray(is_home, dtype=np.float64)
        is_opposite_hand = np.asarray(is_opposite_hand, dtype=np.float64)
        outcomes = np.asarray(outcomes)

        # Apply minimum PA thresholds (group rare players as "replacement")
        from collections import Counter
        batter_counts = Counter(batter_ids)
        pitcher_counts = Counter(pitcher_ids)
        batter_ids = np.array([
            b if batter_counts[b] >= min_pa_batter else "REPL_BATTER"
            for b in batter_ids
        ])
        pitcher_ids = np.array([
            p if pitcher_counts[p] >= min_pa_pitcher else "REPL_PITCHER"
            for p in pitcher_ids
        ])

        # Build index mappings
        self._build_indices(batter_ids, pitcher_ids, stadium_ids)
        b_idx, p_idx, s_idx = self._encode(batter_ids, pitcher_ids, stadium_ids)

        # One-hot encode outcomes
        outcome_to_idx = {c: i for i, c in enumerate(OUTCOME_CATEGORIES)}
        y_idx = np.array([outcome_to_idx[o] for o in outcomes])
        Y = np.zeros((n, K))
        Y[np.arange(n), y_idx] = 1.0

        # Initialize parameters
        # Start intercepts at log base rates
        base_rates = Y.mean(axis=0)
        base_rates = np.clip(base_rates, 1e-8, 1.0)
        alpha = np.log(base_rates)
        alpha -= alpha.mean()  # center

        B_b = np.zeros((self.n_batters_, K))
        B_p = np.zeros((self.n_pitchers_, K))
        B_s = np.zeros((self.n_stadiums_, K))
        zeta = np.zeros(K)
        theta = np.zeros(K)

        # Previous iterates for Nesterov momentum (all params)
        B_b_prev = B_b.copy()
        B_p_prev = B_p.copy()
        B_s_prev = B_s.copy()
        alpha_prev = alpha.copy()
        zeta_prev = zeta.copy()
        theta_prev = theta.copy()

        s = self.step_size
        s0 = self.step_size

        def _objective(alpha, Bb, Bp, Bs, zeta, theta):
            eta = self._compute_eta(b_idx, p_idx, s_idx, is_home, is_opposite_hand,
                                    alpha, Bb, Bp, Bs, zeta, theta)
            v = _log_likelihood(eta, Y)
            v += self.lam_batter * np.linalg.svd(Bb, compute_uv=False).sum()
            v += self.lam_pitcher * np.linalg.svd(Bp, compute_uv=False).sum()
            v += self.lam_stadium * np.linalg.svd(Bs, compute_uv=False).sum()
            return v

        obj = _objective(alpha, B_b, B_p, B_s, zeta, theta)

        for t in range(self.max_iter):
            # ── Nesterov momentum extrapolation (all parameters) ──
            momentum = t / (t + 3.0)
            A_b = B_b + momentum * (B_b - B_b_prev)
            A_p = B_p + momentum * (B_p - B_p_prev)
            A_s = B_s + momentum * (B_s - B_s_prev)
            A_alpha = alpha + momentum * (alpha - alpha_prev)
            A_zeta = zeta + momentum * (zeta - zeta_prev)
            A_theta = theta + momentum * (theta - theta_prev)

            # Gradient at momentum point (consistent across all params)
            eta = self._compute_eta(b_idx, p_idx, s_idx, is_home, is_opposite_hand,
                                    A_alpha, A_b, A_p, A_s, A_zeta, A_theta)
            g_alpha, g_B_b, g_B_p, g_B_s, g_zeta, g_theta = \
                self._compute_gradient(eta, Y, b_idx, p_idx, s_idx,
                                       is_home, is_opposite_hand)

            # ── Proximal gradient step with backtracking ──
            # Try to grow step size back toward initial (recover after shrinks)
            s = min(s * 1.2, s0)

            # Compute objective at momentum point for backtracking reference
            obj_mom = _objective(A_alpha, A_b, A_p, A_s, A_zeta, A_theta)

            accepted = False
            for _bt in range(12):
                # Gradient step from momentum-extrapolated point
                alpha_new = A_alpha - s * g_alpha
                zeta_new = A_zeta - s * g_zeta
                theta_new = A_theta - s * g_theta
                B_b_new = _svd_soft_threshold(A_b - s * g_B_b, s * self.lam_batter)
                B_p_new = _svd_soft_threshold(A_p - s * g_B_p, s * self.lam_pitcher)
                B_s_new = _svd_soft_threshold(A_s - s * g_B_s, s * self.lam_stadium)

                obj_new = _objective(alpha_new, B_b_new, B_p_new, B_s_new,
                                     zeta_new, theta_new)

                # Accept if we decreased from momentum point
                if obj_new <= obj_mom + 1e-10:
                    accepted = True
                    break
                s *= 0.5

            if not accepted:
                # Backtracking exhausted: reset momentum and try plain gradient
                s = max(s, s0 * 0.01)  # don't let step collapse completely

            # Convergence check
            rel_change = abs(obj - obj_new) / (abs(obj) + 1e-10)

            # Update iterates
            B_b_prev = B_b.copy()
            B_p_prev = B_p.copy()
            B_s_prev = B_s.copy()
            alpha_prev = alpha.copy()
            zeta_prev = zeta.copy()
            theta_prev = theta.copy()

            B_b = B_b_new
            B_p = B_p_new
            B_s = B_s_new
            alpha = alpha_new
            zeta = zeta_new
            theta = theta_new
            obj = obj_new

            if self.verbose and (t % 50 == 0 or t == self.max_iter - 1):
                rank_b = (np.linalg.svd(B_b, compute_uv=False) > 1e-6).sum()
                rank_p = (np.linalg.svd(B_p, compute_uv=False) > 1e-6).sum()
                print(f"  iter {t:4d} | obj={obj:.6f} | step={s:.6f} | "
                      f"rank_b={rank_b} rank_p={rank_p} | Δ={rel_change:.2e}")

            if rel_change < self.tol and t > 10:
                if self.verbose:
                    print(f"  Converged at iteration {t}")
                break

        # Store learned parameters
        self.alpha_ = alpha
        self.B_batter_ = B_b
        self.B_pitcher_ = B_p
        self.B_stadium_ = B_s
        self.zeta_ = zeta
        self.theta_ = theta
        self.n_iter_ = t + 1

        return self

    def predict_proba(self, batter_ids, pitcher_ids, stadium_ids,
                      is_home, is_opposite_hand) -> np.ndarray:
        """Predict outcome probabilities for new PAs.

        Returns (n, 9) array of probabilities over OUTCOME_CATEGORIES.
        """
        # Convert to string arrays for consistent lookup (model stores string keys)
        batter_ids = np.array([str(b) for b in batter_ids])
        pitcher_ids = np.array([str(p) for p in pitcher_ids])
        stadium_ids = np.array([str(s) for s in stadium_ids])
        is_home = np.asarray(is_home, dtype=np.float64)
        is_opposite_hand = np.asarray(is_opposite_hand, dtype=np.float64)

        # Map unseen to replacement
        batter_ids = np.array([
            b if b in self.batter_idx_ else "REPL_BATTER" for b in batter_ids
        ])
        pitcher_ids = np.array([
            p if p in self.pitcher_idx_ else "REPL_PITCHER" for p in pitcher_ids
        ])
        first_stadium = next(iter(self.stadium_idx_))
        stadium_ids = np.array([
            s if s in self.stadium_idx_ else first_stadium for s in stadium_ids
        ])

        b_idx, p_idx, s_idx = self._encode(batter_ids, pitcher_ids, stadium_ids)

        eta = self._compute_eta(b_idx, p_idx, s_idx, is_home, is_opposite_hand,
                                self.alpha_, self.B_batter_, self.B_pitcher_,
                                self.B_stadium_, self.zeta_, self.theta_)

        return softmax(eta, axis=1)

    def get_batter_skills(self) -> dict:
        """Extract latent batter skills via SVD of B_batter."""
        U, s, Vt = np.linalg.svd(self.B_batter_, full_matrices=False)
        nonzero = s > 1e-6
        return {
            "singular_values": s[nonzero],
            "outcome_loadings": Vt[nonzero],  # rows = skills, cols = outcomes
            "batter_scores": U[:, nonzero] * s[np.newaxis, nonzero],
            "outcome_names": OUTCOME_CATEGORIES,
            "batter_ids": list(self.batter_idx_.keys()),
        }

    def get_pitcher_skills(self) -> dict:
        """Extract latent pitcher skills via SVD of B_pitcher."""
        U, s, Vt = np.linalg.svd(self.B_pitcher_, full_matrices=False)
        nonzero = s > 1e-6
        return {
            "singular_values": s[nonzero],
            "outcome_loadings": Vt[nonzero],
            "pitcher_scores": U[:, nonzero] * s[np.newaxis, nonzero],
            "outcome_names": OUTCOME_CATEGORIES,
            "pitcher_ids": list(self.pitcher_idx_.keys()),
        }

    def deviance(self, batter_ids, pitcher_ids, stadium_ids,
                 is_home, is_opposite_hand, outcomes) -> float:
        """Compute multinomial deviance on held-out data."""
        P = self.predict_proba(batter_ids, pitcher_ids, stadium_ids,
                               is_home, is_opposite_hand)
        outcome_to_idx = {c: i for i, c in enumerate(OUTCOME_CATEGORIES)}
        y_idx = np.array([outcome_to_idx[o] for o in outcomes])
        n = len(outcomes)
        # -2 * sum(log(p_observed))
        log_probs = np.log(np.clip(P[np.arange(n), y_idx], 1e-15, 1.0))
        return -2.0 * log_probs.sum()

    def null_deviance(self, outcomes) -> float:
        """Deviance of a null model (predict training base rates)."""
        outcome_to_idx = {c: i for i, c in enumerate(OUTCOME_CATEGORIES)}
        y_idx = np.array([outcome_to_idx[o] for o in outcomes])
        # Base rates from intercepts
        base_probs = softmax(self.alpha_)
        log_probs = np.log(np.clip(base_probs[y_idx], 1e-15, 1.0))
        return -2.0 * log_probs.sum()
