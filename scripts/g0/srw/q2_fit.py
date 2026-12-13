"""SRW WP6 (Q2 fit part): statistics, cross-validation, ridge, reduced-rank regression, oracle subspaces, spans, principal angles. Pure numpy, float64 everywhere, CPU only.

Notation (spec 4.2): z = x_q (the INT4 layer-12 row), y = dx = x_fp - x_q (the target; sign FP MINUS quantized, so `x_q + delta` is the repaired row), fitted on FLORES dev only.
All sums are accumulated in float64 in coordinates shifted by two constants (fixed from the first batch) so that a large mean (massive-activation dimensions) does not destroy the centred covariances.

Deviation from the literal spec text (logged in the report): the language-balanced GLOBAL fit uses the covariance of the equal-weight (1/L) MIXTURE of the languages, i.e. each language's second moments about the common global mean
(within-language covariance plus the between-language term), not the plain average of within-language covariances; the two differ whenever the language means differ, and only the mixture is consistent with one global intercept m_g, mu_g.

Guards (each has a test): fit rows must come from the dev split (`FitLeakageError` otherwise), BOS rows are refused, folds are by sentence id (shared by all languages), the ridge strength is chosen by CV on dev folds only, per-language fits read only that language's rows."""
import hashlib
from dataclasses import dataclass, field

import numpy as np

N_FOLDS = 5
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
RANKS = (1, 2, 8, 64)
FIT_SPLIT = "dev"


class FitLeakageError(ValueError):
    """Rows that are not FLORES dev rows, or dev strings that also occur in the evaluation set, reached the fit."""


def fold_of(sent_id, n_folds=N_FOLDS):
    """Sentence-level fold, `int(sha256("q2:<id>"), 16) % 5`: the same in every language, so a sentence and its translations are never split."""
    return int(hashlib.sha256(f"q2:{int(sent_id)}".encode()).hexdigest(), 16) % n_folds


def to64(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().double().numpy()          # bf16/float32 -> float64 is exact
    return np.asarray(x, dtype=np.float64)


def check_fit_eval_disjoint(dev_lines, test_lines):
    """G-DISJ as an exception: {language: [dev strings at the fit ids]} vs {language: [devtest strings at the eval ids]}."""
    from srw import common as cm
    res = cm.check_disjoint(dev_lines, test_lines)
    if not res["ok"]:
        raise FitLeakageError(f"dev and devtest share sentences: {res['overlaps']}")
    return res


# ------------------------------------------------------------------------------------------------ moments
@dataclass
class Moments:
    """Per-token raw moments of the shifted variables z' = z - shz, y' = y - shy (an empirical distribution), optional weight `w` (total mixture weight)."""
    n: float
    ez: np.ndarray
    ey: np.ndarray
    ezz: np.ndarray
    eyz: np.ndarray
    eyy: float          # E |y'|^2
    shz: np.ndarray
    shy: np.ndarray
    w: float = 1.0

    def mean_z(self):
        return self.shz + self.ez

    def mean_y(self):
        return self.shy + self.ey

    def czz(self):
        return self.ezz - np.outer(self.ez, self.ez)

    def cyz(self):
        return self.eyz - np.outer(self.ey, self.ez)


def mix(moments, weights):
    """Weighted mixture of distributions (weights need not sum to 1; they are normalised, the sum is kept in `.w`)."""
    weights = np.asarray(weights, dtype=np.float64)
    tot = float(weights.sum())
    if tot <= 0:
        raise ValueError("mixture of zero total weight")
    p = weights / tot
    m0 = moments[0]
    out = Moments(n=float(sum(m.n for m in moments)), ez=sum(pi * m.ez for pi, m in zip(p, moments)), ey=sum(pi * m.ey for pi, m in zip(p, moments)),
                  ezz=sum(pi * m.ezz for pi, m in zip(p, moments)), eyz=sum(pi * m.eyz for pi, m in zip(p, moments)),
                  eyy=float(sum(pi * m.eyy for pi, m in zip(p, moments))), shz=m0.shz, shy=m0.shy, w=tot)
    return out


class Stats:
    """Sufficient statistics of (z, y) rows per (language, fold), float64. Memory: two d x d matrices per (language, fold) plus one per language (d = 2304, 27 languages: about 12 GB)."""

    def __init__(self, d, languages, n_folds=N_FOLDS):
        self.d, self.languages, self.n_folds = int(d), list(languages), int(n_folds)
        self.shz = self.shy = None
        self._f = {}       # (lang, fold) -> dict(n, sz, sy, szz, syz, tyy)
        self._syy = {}     # lang -> sum y' y'^T (all folds)

    # --- accumulation
    def add_rows(self, lang, split, sent_ids, x_q, x_fp, is_bos):
        """Rows [N, d] of VALID content tokens of one language. `split` must be "dev"; `is_bos` (bool [N]) must be given and all False; sent_ids [N] are FLORES sentence ids of the rows."""
        if split != FIT_SPLIT:
            raise FitLeakageError(f"fit rows must come from the '{FIT_SPLIT}' split, got '{split}'")
        if lang not in self.languages:
            raise KeyError(f"unknown language {lang!r}")
        if is_bos is None:
            raise ValueError("is_bos must be given explicitly (BOS rows are never fitted)")
        is_bos = np.asarray(is_bos, dtype=bool)
        if is_bos.any():
            raise ValueError(f"{int(is_bos.sum())} BOS rows passed to the fit")
        z, xf = to64(x_q), to64(x_fp)
        if z.shape != xf.shape or z.ndim != 2 or z.shape[1] != self.d:
            raise ValueError(f"expected rows [N, {self.d}], got {z.shape} and {xf.shape}")
        ids = np.asarray(sent_ids)
        if ids.shape != (z.shape[0],) or is_bos.shape != ids.shape:
            raise ValueError("sent_ids and is_bos must have one entry per row")
        if not (np.isfinite(z).all() and np.isfinite(xf).all()):
            raise ValueError("non-finite rows")
        y = xf - z                                                                   # FP minus quantized
        if z.shape[0] == 0:
            return
        if self.shz is None:
            self.shz, self.shy = z.mean(0), y.mean(0)
        z, y = z - self.shz, y - self.shy
        folds = np.array([fold_of(i, self.n_folds) for i in ids])
        for f in np.unique(folds):
            s = folds == f
            zs, ys = z[s], y[s]
            e = self._f.setdefault((lang, int(f)), {"n": 0, "sz": 0.0, "sy": 0.0, "szz": 0.0, "syz": 0.0, "tyy": 0.0})
            e["n"] += int(s.sum()); e["sz"] = e["sz"] + zs.sum(0); e["sy"] = e["sy"] + ys.sum(0)
            e["szz"] = e["szz"] + zs.T @ zs; e["syz"] = e["syz"] + ys.T @ zs; e["tyy"] += float((ys ** 2).sum())
            self._syy[lang] = self._syy.get(lang, 0.0) + ys.T @ ys

    # --- views
    def n(self, lang, fold=None):
        if fold is None:
            return sum(self._f[(lang, f)]["n"] for f in range(self.n_folds) if (lang, f) in self._f)
        return self._f.get((lang, fold), {"n": 0})["n"]

    def _moments(self, lang, folds):
        es = [self._f[(lang, f)] for f in folds if (lang, f) in self._f]
        n = sum(e["n"] for e in es)
        if n == 0:
            raise ValueError(f"no rows for language {lang} in folds {list(folds)}")
        tot = lambda k: sum(e[k] for e in es)
        return Moments(n=float(n), ez=tot("sz") / n, ey=tot("sy") / n, ezz=tot("szz") / n, eyz=tot("syz") / n, eyy=tot("tyy") / n, shz=self.shz, shy=self.shy)

    def lang_moments(self, lang, exclude_fold=None, only_fold=None):
        if only_fold is not None:
            return self._moments(lang, [only_fold])
        return self._moments(lang, [f for f in range(self.n_folds) if f != exclude_fold])

    def lang_S(self, lang):
        """S_l = mean y y^T (uncentred), in ORIGINAL coordinates y = dx (the shift is undone)."""
        n = self.n(lang)
        m = self._moments(lang, range(self.n_folds))
        S = self._syy[lang] / n + np.outer(self.shy, m.ey) + np.outer(m.ey, self.shy) + np.outer(self.shy, self.shy)
        return S


# ------------------------------------------------------------------------------------------------ affine maps
@dataclass
class Affine:
    """delta(z) = mu + A (z - m), with A = U W (rank-k factors, U [d, k] orthonormal columns, W [k, d]) or a dense `A` ([d, d]) or no A (mean shift). Always float64 here."""
    m: np.ndarray
    mu: np.ndarray
    U: np.ndarray = None
    W: np.ndarray = None
    A: np.ndarray = None
    name: str = ""

    def matrix(self):
        if self.U is not None:
            return self.U @ self.W
        if self.A is not None:
            return self.A
        return np.zeros((self.mu.shape[0], self.m.shape[0]))

    @property
    def rank(self):
        return 0 if self.U is None and self.A is None else (self.U.shape[1] if self.U is not None else int(np.linalg.matrix_rank(self.A)))

    def apply(self, z):
        z = to64(z)
        return self.mu + (z - self.m) @ self.matrix().T


def _eigh_desc(M):
    e, Q = np.linalg.eigh((M + M.T) / 2)
    return e[::-1], Q[:, ::-1]


class RidgeSolver:
    """B(c) = Cyz (Czz + c tr(Czz)/d I)^-1 for many c with one eigendecomposition."""
    def __init__(self, czz, cyz):
        self.czz, self.cyz = czz, cyz
        e, Q = np.linalg.eigh((czz + czz.T) / 2)
        self.e, self.Q = np.clip(e, 0, None), Q
        self.lam0 = float(np.trace(czz)) / czz.shape[0]
        if not self.lam0 > 0:
            raise ValueError("degenerate z covariance (trace 0)")
        self.CQ = cyz @ Q

    def B(self, c):
        return (self.CQ / (self.e + c * self.lam0)) @ self.Q.T


def heldout_mse(test, m, mu, A):
    """Mean over the tokens of the test distribution of |y - mu - A (z - m)|^2 (m, mu in ORIGINAL coordinates), from raw moments only."""
    m_, mu_ = m - test.shz, mu - test.shy
    c = mu_ - A @ m_
    base = test.eyy - 2.0 * float(np.sum(A * test.eyz)) + float(np.sum((A @ test.ezz) * A))
    return base - 2.0 * float(c @ (test.ey - A @ test.ez)) + float(c @ c)


def _rrr(B, czz, ranks):
    """Reduced-rank ridge: U_k = top-k eigenvectors of B Czz B^T (the fitted-value covariance), W_k = U_k^T B."""
    M = B @ czz @ B.T
    _, Q = _eigh_desc(M)
    return {k: (Q[:, :k].copy(), Q[:, :k].T @ B) for k in ranks if k <= B.shape[0]}


@dataclass
class ModelSet:
    """The predictive fits of one training population (global, or one language), all with the CV-chosen ridge strength `c`."""
    c: float
    models: dict
    cv: list = field(default_factory=list)       # rows {c, cv_mse, cv_energy, n_folds_used}
    cv_mean_mse: float = float("nan")
    cv_energy: float = float("nan")

    def heldout_r2(self, c=None):
        """CV analogue of the spec's held-out activation R^2 = 1 - sum|dx - delta|^2 / sum|dx|^2 for the chosen ridge (full rank)."""
        row = [r for r in self.cv if r["c"] == (self.c if c is None else c)][0]
        return 1.0 - row["cv_mse"] / row["cv_energy"]


def _cv_select(fold_pairs, cs):
    """fold_pairs: [(train Moments, test Moments with weight w)] -> rows per c (sum of w * held-out mse over folds) and the mean-only reference."""
    rows = {c: 0.0 for c in cs}
    energy, mean_only = 0.0, 0.0
    for train, test in fold_pairs:
        slv = RidgeSolver(train.czz(), train.cyz())
        m, mu = train.mean_z(), train.mean_y()
        for c in cs:
            rows[c] += test.w * heldout_mse(test, m, mu, slv.B(c))
        mean_only += test.w * heldout_mse(test, m, mu, np.zeros_like(slv.CQ @ slv.Q.T))
        energy += test.w * _energy(test)
    return rows, mean_only, energy


def _energy(test):
    """E |y|^2 in original coordinates from the shifted moments."""
    return test.eyy + 2.0 * float(test.shy @ test.ey) + float(test.shy @ test.shy)


def _finish(train_all, cv_rows, mean_only, energy, ranks):
    best = min(cv_rows, key=lambda c: (cv_rows[c], c))
    slv = RidgeSolver(train_all.czz(), train_all.cyz())
    m, mu = train_all.mean_z(), train_all.mean_y()
    B = slv.B(best)
    models = {"mean": Affine(m=m, mu=mu, name="mean"), "ridge": Affine(m=m, mu=mu, A=B, name="ridge")}
    for k, (U, W) in _rrr(B, train_all.czz(), ranks).items():
        models[f"rrr_k{k}"] = Affine(m=m, mu=mu, U=U, W=W, name=f"rrr_k{k}")
    rows = [{"c": c, "cv_mse": cv_rows[c], "cv_energy": energy} for c in sorted(cv_rows)]
    return ModelSet(c=best, models=models, cv=rows, cv_mean_mse=mean_only, cv_energy=energy)


def fit_language(stats, lang, ranks=RANKS, cs=C_GRID):
    """Per-language fit: reads ONLY the rows of `lang`. Lambda by 5-fold CV over sentence folds of the language's dev rows."""
    pairs = []
    n = stats.n(lang)
    for f in range(stats.n_folds):
        nf = stats.n(lang, f)
        if nf == 0:
            continue
        if n - nf == 0:
            raise ValueError(f"{lang}: only one fold has rows, no CV possible")
        test = stats.lang_moments(lang, only_fold=f)
        test.w = nf / n
        pairs.append((stats.lang_moments(lang, exclude_fold=f), test))
    rows, mean_only, energy = _cv_select(pairs, cs)
    return _finish(stats.lang_moments(lang), rows, mean_only, energy, ranks)


def _balanced_train(moments):
    """Equal-weight mixture of per-language distributions; its centred second moments are exactly the 'within + between' terms about the global mean."""
    return mix(moments, np.ones(len(moments)))


def fit_global(stats, languages=None, ranks=RANKS, cs=C_GRID):
    """Language-balanced global fit (weight 1/L per language, not per token)."""
    langs = list(languages or stats.languages)
    pairs = []
    for f in range(stats.n_folds):
        present = [l for l in langs if stats.n(l, f) > 0]
        if not present:
            continue
        train = _balanced_train([stats.lang_moments(l, exclude_fold=f) for l in langs])
        tw = [stats.n(l, f) / stats.n(l) / len(langs) for l in present]
        test = mix([stats.lang_moments(l, only_fold=f) for l in present], tw)
        pairs.append((train, test))
    rows, mean_only, energy = _cv_select(pairs, cs)
    return _finish(_balanced_train([stats.lang_moments(l) for l in langs]), rows, mean_only, energy, ranks)


def fit_all(stats, ranks=RANKS, cs=C_GRID):
    """{"global": ModelSet, "lang": {lang: ModelSet}} plus the flat CV table."""
    out = {"global": fit_global(stats, ranks=ranks, cs=cs), "lang": {l: fit_language(stats, l, ranks=ranks, cs=cs) for l in stats.languages}}
    table = [dict(model="global", **r, chosen=r["c"] == out["global"].c) for r in out["global"].cv]
    for l, ms in out["lang"].items():
        table += [dict(model=l, **r, chosen=r["c"] == ms.c) for r in ms.cv]
    out["cv_table"] = table
    return out


# ------------------------------------------------------------------------------------------------ oracle subspaces, spans, angles
def top_eigvecs(S, k):
    """Top-k eigenvectors (columns, descending eigenvalue) of the symmetric PSD matrix S."""
    _, Q = _eigh_desc(S)
    return Q[:, :k].copy()


def oracle_subspaces(stats, kmax=max(RANKS)):
    """V = top-kmax eigenvectors of S = mean y y^T (uncentred): global = equal-weight average of the per-language S_l; slice [:, :k] for rank k."""
    Ss = {l: stats.lang_S(l) for l in stats.languages}
    return {"global": top_eigvecs(sum(Ss.values()) / len(Ss), kmax), "lang": {l: top_eigvecs(S, kmax) for l, S in Ss.items()}}


def orthonormal_basis(rows, rtol=1e-10):
    """Orthonormal basis (columns [d, r]) of the span of the rows [n, d]; r = numerical rank (linearly dependent rows do not inflate it)."""
    rows = to64(rows)
    _, s, Vt = np.linalg.svd(rows, full_matrices=False)
    r = int((s > rtol * s.max()).sum()) if s.size and s.max() > 0 else 0
    return Vt[:r].T.copy()


def haar_subspace(d, k, seed):
    """Seeded Haar-random k-dimensional subspace (columns [d, k]); QR of a Gaussian with the sign of R's diagonal fixed."""
    g = np.random.default_rng(seed)
    Q, R = np.linalg.qr(g.standard_normal((d, k)))
    return Q * np.sign(np.diag(R))


def principal_cosines(A, B):
    """Cosines of the principal angles between span(A) and span(B) (columns; orthonormalised first), descending."""
    QA, QB = orthonormal_basis(A.T), orthonormal_basis(B.T)
    return np.clip(np.linalg.svd(QA.T @ QB, compute_uv=False), 0.0, 1.0)


def principal_angles(A, B):
    return np.arccos(principal_cosines(A, B))


def subspace_overlap(A, B):
    """ov(A, B) = |U_A^T U_B|_F^2 / min(k_A, k_B) with orthonormalised bases: 1 for nested, 0 for orthogonal, about max(k)/d for independent random subspaces."""
    QA, QB = orthonormal_basis(A.T), orthonormal_basis(B.T)
    return float(np.sum((QA.T @ QB) ** 2) / min(QA.shape[1], QB.shape[1]))
