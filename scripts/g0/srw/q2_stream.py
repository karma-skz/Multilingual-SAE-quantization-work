"""SRW WP6 (Q2 low-memory fit): the same fit as `q2_fit.Stats` + `fit_all` + `oracle_subspaces`, with ONE language's d x d statistics alive at a time.

Why: `q2_fit.Stats` keeps two d x d float64 matrices per (language, fold) plus one per language: (2 x 5 + 1) x 27 x 42.5 MB = 12.6 GB at d = 2304, more than the host budget (about 15 GB) of the Ada job.

Scheme (no statistical change; every quantity is the one the full path computes, only the order of summation differs):
  * a language's rows go into a private `q2_fit.Stats` (same class, same guards), which uses the SAME two shift vectors as every other language (fixed from the very first rows of the run);
  * `finish_language(l)` (called when the next language starts, or explicitly): per-language fit and CV (`q2_fit.fit_language`), the language's S_l and its top oracle eigenvectors, and the contributions of the language to the GLOBAL
    fold sums: for each fold f the leave-fold-out moments (weight 1/L, they form the global training distribution of fold f), the fold's own moments (weight n_lf / n_l / L, they form the global test distribution of fold f), the
    all-fold moments (global final fit) and S_l; then the language's Stats is dropped;
  * `finalize()`: the global ridge CV, choice of lambda, final global fit and global oracle subspace from the fold sums, with the very functions of `q2_fit` (`_cv_select`, `_finish`).
Kept per language afterwards: the small models (means, rank factors U [d, k], W [k, d]) and, optionally compact, the dense ridge matrix (float32 is exactly what `q2_deltas.affine_delta_fn` casts to, so the evaluated delta is unchanged)."""
import numpy as np

from srw import q2_fit as qf

_FIELDS = ("ez", "ey", "ezz", "eyz")


class _Acc:
    """Running weighted sum of `Moments` (all with the same shifts): equals `q2_fit.mix` up to the order of summation."""
    def __init__(self):
        self.w = 0.0
        self.n = 0.0
        self.eyy = 0.0
        self.s = {k: None for k in _FIELDS}

    def add(self, m, w):
        self.w += w
        self.n += m.n
        self.eyy += w * m.eyy
        for k in _FIELDS:
            v = w * getattr(m, k)
            self.s[k] = v if self.s[k] is None else self.s[k] + v

    def moments(self, shz, shy):
        if self.w <= 0:
            raise ValueError("empty accumulator")
        return qf.Moments(n=self.n, **{k: self.s[k] / self.w for k in _FIELDS}, eyy=self.eyy / self.w, shz=shz, shy=shy, w=self.w)


def peak_memory_gb(d=2304, n_languages=27, n_folds=5, compact_ridge=True):
    """Estimated host memory (GB) of the Q2 fit stage's statistics: the full-`Stats` scheme and this streaming scheme (float64 d x d matrices of 8 d^2 bytes)."""
    mat = 8.0 * d * d / 1e9
    full = (2 * n_folds + 1) * n_languages * mat
    acc = (4 * n_folds + 3) * mat                       # train_f (2) + test_f (2) per fold, all-fold (2), S sum (1)
    cur = (2 * n_folds + 1) * mat                       # the live language's Stats
    pairs = 4 * n_folds * mat                           # fit_language materialises (train, test) moments of the 5 folds (2 matrices each)
    solver = 6 * mat                                    # eigendecomposition workspace (Q, C Q, B, B Czz B^T, ...)
    ridge = (0.5 if compact_ridge else 1.0) * n_languages * mat
    return {"matrix_gb": mat, "full_stats_gb": full, "streaming_peak_gb": acc + cur + pairs + solver + ridge,
            "streaming_parts_gb": {"global_fold_sums": acc, "live_language_stats": cur, "fold_moment_pairs": pairs, "solver_workspace": solver, "per_language_ridge": ridge}}


class StreamingFitter:
    def __init__(self, d, languages, ranks=qf.RANKS, cs=qf.C_GRID, kmax=None, compact_ridge=True, n_folds=qf.N_FOLDS):
        self.d, self.languages, self.ranks, self.cs = int(d), list(languages), tuple(ranks), tuple(cs)
        self.kmax, self.compact, self.n_folds = int(kmax or max(ranks)), bool(compact_ridge), int(n_folds)
        self._cur, self._cur_lang = None, None
        self._shifts = None
        self._done, self._lang_fits, self._lang_V = [], {}, {}
        L = len(self.languages)
        self._L = L
        self._train = [_Acc() for _ in range(self.n_folds)]
        self._test = [_Acc() for _ in range(self.n_folds)]
        self._full, self._S = _Acc(), np.zeros((self.d, self.d))

    def live_languages(self):
        return [self._cur_lang] if self._cur_lang is not None else []

    def add_rows(self, lang, split, sent_ids, x_q, x_fp, is_bos):
        if lang in self._done:
            raise ValueError(f"language {lang!r} is already finished: its rows must be contiguous")
        if lang != self._cur_lang:
            if lang not in self.languages:
                raise KeyError(f"unknown language {lang!r}")
            if self._cur_lang is not None:
                self.finish_language(self._cur_lang)
            self._cur = qf.Stats(self.d, [lang], self.n_folds)
            if self._shifts is not None:
                self._cur.shz, self._cur.shy = self._shifts
            self._cur_lang = lang
        self._cur.add_rows(lang, split, sent_ids, x_q, x_fp, is_bos)
        if self._shifts is None and self._cur.shz is not None:
            self._shifts = (self._cur.shz, self._cur.shy)

    def finish_language(self, lang):
        if lang != self._cur_lang:
            raise ValueError(f"{lang!r} is not the language being accumulated ({self._cur_lang!r})")
        st = self._cur
        if st.shz is None:
            raise ValueError(f"no rows were added for {lang!r}")
        n_l = st.n(lang)
        ms = qf.fit_language(st, lang, ranks=self.ranks, cs=self.cs)
        if self.compact:
            r = ms.models["ridge"]
            r.A = r.A.astype(np.float32)
        S = st.lang_S(lang)
        self._lang_V[lang] = qf.top_eigvecs(S, self.kmax)
        self._S += S
        for f in range(self.n_folds):
            self._train[f].add(st.lang_moments(lang, exclude_fold=f), 1.0)
            n_lf = st.n(lang, f)
            if n_lf > 0:
                self._test[f].add(st.lang_moments(lang, only_fold=f), n_lf / n_l / self._L)
        self._full.add(st.lang_moments(lang), 1.0)
        self._lang_fits[lang] = ms
        self._done.append(lang)
        self._cur, self._cur_lang = None, None

    def finalize(self):
        """-> (fit, oracle): `fit` as `q2_fit.fit_all` ({"global": ModelSet, "lang": {code: ModelSet}, "cv_table": [...]}), `oracle` as `q2_fit.oracle_subspaces` (columns = top eigenvectors, kmax of them)."""
        if self._cur_lang is not None:
            self.finish_language(self._cur_lang)
        missing = [l for l in self.languages if l not in self._done]
        if missing:
            raise ValueError(f"languages without rows: {missing}")
        shz, shy = self._shifts
        pairs = [(self._train[f].moments(shz, shy), self._test[f].moments(shz, shy)) for f in range(self.n_folds) if self._test[f].w > 0]
        rows, mean_only, energy = qf._cv_select(pairs, self.cs)
        del pairs
        g = qf._finish(self._full.moments(shz, shy), rows, mean_only, energy, self.ranks)
        fit = {"global": g, "lang": {l: self._lang_fits[l] for l in self.languages}}
        table = [dict(model="global", **r, chosen=r["c"] == g.c) for r in g.cv]
        for l, ms in fit["lang"].items():
            table += [dict(model=l, **r, chosen=r["c"] == ms.c) for r in ms.cv]
        fit["cv_table"] = table
        oracle = {"global": qf.top_eigvecs(self._S / self._L, self.kmax), "lang": {l: self._lang_V[l] for l in self.languages}}
        return fit, oracle
