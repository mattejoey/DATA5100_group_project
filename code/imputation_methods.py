"""Imputation methods and evaluation helpers for the BCSC Risk Estimation dataset.

The data are aggregated: each row is a unique combination of risk factors and outcome, and ``count`` is
the number of mammograms the row represents. Every fit, imputation model and metric therefore uses
``count`` as a frequency weight.

Coding conventions used throughout (raw BCSC codes are kept):
* ``9`` (UNKNOWN) is a missing answer, except for ``agegrp`` where 9 means ages 75-79.
* ``8`` (NOT_APPLICABLE) is a new code for ``surgmeno`` and ``hrt`` in women who are not
  postmenopausal. These questions only apply to postmenopausal women, so this is structural and is never imputed.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

COLUMNS = ['menopaus', 'agegrp', 'density', 'race', 'hispanic', 'bmi', 'agefirst', 'nrelbc',
           'brstproc', 'lastmamm', 'surgmeno', 'hrt', 'invasive', 'cancer', 'training', 'count']
PREDICTORS = COLUMNS[:12]
UNKNOWN = 9
NOT_APPLICABLE = 8
POST_ONLY = ['surgmeno', 'hrt']

# Known (non-missing) levels of every variable that can be unknown. Menopause comes first because
# surgmeno and hrt depend on it.
LEVELS = {
    'menopaus': [0, 1], 'density': [1, 2, 3, 4], 'race': [1, 2, 3, 4, 5], 'hispanic': [0, 1],
    'bmi': [1, 2, 3, 4], 'agefirst': [0, 1, 2], 'nrelbc': [0, 1, 2], 'brstproc': [0, 1],
    'lastmamm': [0, 1], 'surgmeno': [0, 1], 'hrt': [0, 1],
}
IMPUTABLE = list(LEVELS)
ALL_LEVELS = {c: list(range(1, 11)) if c == 'agegrp'
              else LEVELS[c] + ([NOT_APPLICABLE] if c in POST_ONLY else []) + [UNKNOWN]
              for c in PREDICTORS}

LABELS = {
    'menopaus': {0: 'Premenopausal', 1: 'Postmenopausal', 9: 'Unknown'},
    'agegrp': {1: '35-39', 2: '40-44', 3: '45-49', 4: '50-54', 5: '55-59',
               6: '60-64', 7: '65-69', 8: '70-74', 9: '75-79', 10: '80-84'},
    'density': {1: 'Almost entirely fat', 2: 'Scattered fibroglandular', 3: 'Heterogeneously dense',
                4: 'Extremely dense', 9: 'Unknown'},
    'race': {1: 'White', 2: 'Asian/Pacific Islander', 3: 'Black', 4: 'Native American',
             5: 'Other/mixed', 9: 'Unknown'},
    'hispanic': {0: 'No', 1: 'Yes', 9: 'Unknown'},
    'bmi': {1: '10-24.99', 2: '25-29.99', 3: '30-34.99', 4: '35+', 9: 'Unknown'},
    'agefirst': {0: '<30', 1: '30+', 2: 'Nulliparous', 9: 'Unknown'},
    'nrelbc': {0: '0', 1: '1', 2: '2+', 9: 'Unknown'},
    'brstproc': {0: 'No', 1: 'Yes', 9: 'Unknown'},
    'lastmamm': {0: 'Negative', 1: 'False positive', 9: 'Unknown'},
    'surgmeno': {0: 'Natural', 1: 'Surgical', 8: 'Not applicable', 9: 'Unknown'},
    'hrt': {0: 'No', 1: 'Yes', 8: 'Not applicable', 9: 'Unknown'},
}


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def load(path):
    """Read a BCSC risk file and recode surgmeno/hrt to 'not applicable' for non-postmenopausal women."""
    df = pd.read_csv(path, sep=r'\s+', header=None, names=COLUMNS)
    not_post = df['menopaus'] != 1
    assert (df.loc[not_post, POST_ONLY] == UNKNOWN).all().all()
    df.loc[not_post, POST_ONLY] = NOT_APPLICABLE
    return df


def missing_mask(X):
    """True where a variable is a genuine unknown (not 'not applicable')."""
    return X[IMPUTABLE] == UNKNOWN


def _distribution(X, w, col, by=None):
    """Count-weighted distribution of the known levels of `col`, optionally within groups of `by`."""
    known = X[col].isin(LEVELS[col]).to_numpy()
    if col in POST_ONLY:
        known = known & (X['menopaus'] == 1).to_numpy()
    groups = X[by].to_numpy()[known] if by else np.zeros(known.sum(), dtype=int)
    table = pd.crosstab(groups, X[col].to_numpy()[known], values=np.asarray(w, float)[known], aggfunc='sum')
    table = table.reindex(columns=LEVELS[col]).fillna(0)
    return table.div(table.sum(axis=1), axis=0)


def _choose(probs, levels, stochastic, rng):
    """Pick a level per row: the most likely one, or a random draw from the probabilities."""
    if stochastic:
        idx = (probs.cumsum(axis=1) < rng.random((len(probs), 1))).sum(axis=1)
        idx = np.minimum(idx, probs.shape[1] - 1)
    else:
        idx = probs.argmax(axis=1)
    return np.asarray(levels)[idx]


def _resolve_post_only(X, meno_missing):
    """After menopause is imputed, surgmeno/hrt become 'unknown' (to impute) for women imputed as
    postmenopausal and 'not applicable' for everyone else whose menopause was unknown."""
    post = meno_missing & (X['menopaus'] == 1).to_numpy()
    for col in POST_ONLY:
        X.loc[meno_missing, col] = NOT_APPLICABLE
        X.loc[post, col] = UNKNOWN


# ----------------------------------------------------------------------------------------------
# Imputers. All are fitted on training data only and then applied to any data set.
# ----------------------------------------------------------------------------------------------
class CellImputer:
    """Mode imputation (stochastic=False) or random hot-deck imputation (stochastic=True).

    With ``by='agegrp'`` the mode / donor distribution is computed within each age group (adjustment
    cell). All distributions are weighted by ``count``.
    """

    def __init__(self, by=None, stochastic=False):
        self.by, self.stochastic = by, stochastic

    def fit(self, X, w):
        self.overall_ = {c: _distribution(X, w, c) for c in IMPUTABLE}
        self.cells_ = {c: _distribution(X, w, c, self.by) for c in IMPUTABLE} if self.by else self.overall_
        return self

    def probabilities(self, X, col, rows):
        overall = self.overall_[col].to_numpy()[0]
        if not self.by:
            return np.tile(overall, (int(rows.sum()), 1))
        probs = self.cells_[col].reindex(X.loc[rows, self.by].to_numpy()).to_numpy(copy=True)
        probs[np.isnan(probs).any(axis=1)] = overall
        return probs

    def fill(self, X, col, rows, rng):
        if rows.any():
            X.loc[rows, col] = _choose(self.probabilities(X, col, rows), LEVELS[col], self.stochastic, rng)

    def transform(self, X, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        X = X[PREDICTORS].reset_index(drop=True).copy()
        meno_missing = (X['menopaus'] == UNKNOWN).to_numpy()
        self.fill(X, 'menopaus', meno_missing, rng)
        _resolve_post_only(X, meno_missing)
        for col in IMPUTABLE[1:]:
            self.fill(X, col, (X[col] == UNKNOWN).to_numpy(), rng)
        return X


DISTANCE_COLS = ['agegrp', 'menopaus', 'density', 'race', 'hispanic', 'bmi', 'agefirst', 'nrelbc',
                 'brstproc', 'lastmamm']


class KNNImputer:
    """k-nearest-neighbour imputation for categorical data.

    Donors are the fully observed training records (aggregated to unique risk-factor patterns, with
    their total count). Distance is the number of mismatching variables among the variables the
    recipient has observed (Hamming distance); ties are broken at random. Each missing value is the
    count-weighted majority vote of the k nearest donors. surgmeno/hrt are excluded from the distance
    because they are determined by menopausal status, and are voted on only by postmenopausal donors.
    """

    stochastic = False

    def __init__(self, k=10, chunk=512):
        self.k, self.chunk = k, chunk

    @staticmethod
    def _onehot(X):
        blocks = []
        for col in DISTANCE_COLS:
            levels = np.array(ALL_LEVELS[col] if col == 'agegrp' else LEVELS[col])
            blocks.append(X[col].to_numpy()[:, None] == levels[None, :])
        return np.hstack(blocks).astype(np.float32)

    def fit(self, X, w):
        complete = ~missing_mask(X).any(axis=1).to_numpy()
        donors = (X.loc[complete, PREDICTORS].assign(w=np.asarray(w, float)[complete])
                  .groupby(PREDICTORS, as_index=False)['w'].sum())
        self.donor_values_ = donors[PREDICTORS].to_numpy()
        self.donor_weights_ = donors['w'].to_numpy()
        self.donor_onehot_ = self._onehot(donors).T.copy()
        self.fallback_ = CellImputer(by='agegrp').fit(X, w)
        return self

    def _impute_patterns(self, patterns, rng):
        values = patterns[PREDICTORS].to_numpy().copy()
        position = {c: i for i, c in enumerate(PREDICTORS)}
        recipients = self._onehot(patterns)
        n_observed = recipients.sum(axis=1)
        k = min(self.k, len(self.donor_weights_))
        for start in range(0, len(values), self.chunk):
            block = values[start:start + self.chunk]
            distance = n_observed[start:start + self.chunk, None] - recipients[start:start + self.chunk] @ self.donor_onehot_
            distance += rng.random(distance.shape, dtype=np.float32) * 0.5
            neighbours = np.argpartition(distance, k - 1, axis=1)[:, :k]
            nb_values = self.donor_values_[neighbours]
            nb_weights = self.donor_weights_[neighbours]
            meno_missing = block[:, position['menopaus']] == UNKNOWN
            for col in IMPUTABLE:
                j = position[col]
                if col in POST_ONLY:
                    newly_post = meno_missing & (block[:, position['menopaus']] == 1)
                    block[meno_missing, j] = NOT_APPLICABLE
                    block[newly_post, j] = UNKNOWN
                rows = block[:, j] == UNKNOWN
                if not rows.any():
                    continue
                votes = np.stack([(nb_weights[rows] * (nb_values[rows, :, j] == lev)).sum(axis=1)
                                  for lev in LEVELS[col]], axis=1)
                choice = np.asarray(LEVELS[col])[votes.argmax(axis=1)]
                no_votes = votes.sum(axis=1) == 0
                if no_votes.any():
                    frame = pd.DataFrame(block[rows][no_votes], columns=PREDICTORS)
                    probs = self.fallback_.probabilities(frame, col, np.ones(len(frame), bool))
                    choice[no_votes] = np.asarray(LEVELS[col])[probs.argmax(axis=1)]
                block[rows, j] = choice
            values[start:start + self.chunk] = block
        return values

    def transform(self, X, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        X = X[PREDICTORS].reset_index(drop=True).copy()
        need = missing_mask(X).any(axis=1).to_numpy()
        patterns = X.loc[need].drop_duplicates().reset_index(drop=True)
        filled = self._impute_patterns(patterns, rng)
        lookup = pd.MultiIndex.from_frame(patterns).get_indexer(pd.MultiIndex.from_frame(X.loc[need]))
        X.loc[need, PREDICTORS] = filled[lookup]
        return X


class ChainedImputer:
    """Iterative (chained-equation) imputation, one classifier per variable.

    * ``method='mice'``: multinomial logistic regression; missing values are **drawn** from the
      predicted probabilities, so repeated calls give multiple imputations (MICE, van Buuren 2011).
    * ``method='missforest'``: random forest; missing values are set to the most likely class
      (missForest, Stekhoven & Buhlmann 2012).

    Start values come from age-stratified hot deck (MICE) or mode (missForest). Each variable is then
    re-imputed from all the other risk factors for ``n_iter`` cycles. The outcome is **not** used,
    because it is unknown when a prediction is made for a new woman. The fitted models of every cycle
    are stored and replayed in the same order on new data (as scikit-learn's IterativeImputer does).
    """

    def __init__(self, method='mice', n_iter=5, random_state=5100):
        self.method, self.n_iter, self.random_state = method, n_iter, random_state
        self.stochastic = method == 'mice'

    def _new_model(self):
        if self.method == 'mice':
            return LogisticRegression(max_iter=500)
        return RandomForestClassifier(n_estimators=50, min_samples_leaf=5, max_features='sqrt', max_samples=0.3,
                                      n_jobs=-1, random_state=self.random_state)

    @staticmethod
    def _feature_cols(target):
        # surgmeno/hrt are a deterministic function of menopause, so they are not used to predict it
        return [c for c in PREDICTORS if c != target and not (target == 'menopaus' and c in POST_ONLY)]

    def _features(self, X, target):
        cols = self._feature_cols(target)
        if self.method == 'mice':
            return self.encoders_[target].transform(X[cols])
        return X[cols].to_numpy()

    def _run(self, X0, rng, w=None, fit=False):
        X = self.start_.transform(X0, rng)
        meno_missing = (X0['menopaus'] == UNKNOWN).to_numpy()
        if fit:
            self.models_ = []
        for cycle in range(self.n_iter):
            if fit:
                self.models_.append({})
            for col in IMPUTABLE:
                targets = (X0[col] == UNKNOWN).to_numpy()
                if col in POST_ONLY:
                    targets = targets | meno_missing & (X['menopaus'] == 1).to_numpy()
                if fit:
                    observed = X0[col].isin(LEVELS[col]).to_numpy()
                    weights = w[observed] / w[observed].mean()
                    self.models_[cycle][col] = self._new_model().fit(
                        self._features(X.loc[observed], col), X0.loc[observed, col], sample_weight=weights)
                model = self.models_[cycle][col]
                if targets.any():
                    probs = model.predict_proba(self._features(X.loc[targets], col))
                    X.loc[targets, col] = _choose(probs, model.classes_, self.stochastic, rng)
                if col == 'menopaus':
                    post = meno_missing & (X['menopaus'] == 1).to_numpy()
                    for pc in POST_ONLY:
                        X.loc[meno_missing & ~post, pc] = NOT_APPLICABLE
                        self.start_.fill(X, pc, post & (X[pc] == NOT_APPLICABLE).to_numpy(), rng)
        return X

    def fit(self, X, w):
        rng = np.random.default_rng(self.random_state)
        self.start_ = CellImputer(by='agegrp', stochastic=self.stochastic).fit(X, w)
        unique = (X[PREDICTORS].assign(w=np.asarray(w, float))
                  .groupby(PREDICTORS, as_index=False)['w'].sum())
        self.encoders_ = {}
        for col in IMPUTABLE:
            cols = self._feature_cols(col)
            self.encoders_[col] = OneHotEncoder(categories=[ALL_LEVELS[c] for c in cols],
                                                handle_unknown='ignore').fit(unique[cols])
        self._run(unique[PREDICTORS], rng, unique['w'].to_numpy(), fit=True)
        return self

    def transform(self, X, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        return self._run(X[PREDICTORS].reset_index(drop=True), rng)


# ----------------------------------------------------------------------------------------------
# Imputation quality: hide known values at random and check how well each method recovers them
# ----------------------------------------------------------------------------------------------
def mask_completely_at_random(X, rate, rng):
    """Set each known value to UNKNOWN with probability `rate`. As in the real data, hiding menopausal
    status also hides surgmeno/hrt (they are recorded as 'not applicable')."""
    X = X[PREDICTORS].reset_index(drop=True)
    masked_X = X.copy()
    masked = pd.DataFrame(False, index=X.index, columns=IMPUTABLE)
    for col in IMPUTABLE:
        hide = X[col].isin(LEVELS[col]).to_numpy() & (rng.random(len(X)) < rate)
        masked[col] = hide
        masked_X.loc[hide, col] = UNKNOWN
    meno = masked['menopaus'].to_numpy()
    for col in POST_ONLY:
        masked[col] |= meno & X[col].isin(LEVELS[col]).to_numpy()
        masked_X.loc[meno, col] = NOT_APPLICABLE
    return masked_X, masked


def imputation_quality(truth, imputed, masked, w):
    """Count-weighted accuracy and total variation distance (TVD) between the imputed and true
    distributions, per variable, over the values that were hidden."""
    truth = truth[PREDICTORS].reset_index(drop=True)
    w = np.asarray(w, float)
    rows = []
    for col in IMPUTABLE:
        m = masked[col].to_numpy()
        t, i, wm = truth.loc[m, col].to_numpy(), imputed.loc[m, col].to_numpy(), w[m]
        levels = np.union1d(t, i)
        p_true = np.array([wm[t == lev].sum() for lev in levels]) / wm.sum()
        p_imp = np.array([wm[i == lev].sum() for lev in levels]) / wm.sum()
        rows.append({'variable': col, 'accuracy': np.sum(wm * (t == i)) / wm.sum(),
                     'tvd': 0.5 * np.abs(p_true - p_imp).sum(), 'hidden_mammograms': wm.sum()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Prediction models
# ----------------------------------------------------------------------------------------------
def make_model(name, flag_cols=(), random_state=5100):
    """Logistic regression and random forest use one-hot encoding; gradient boosting uses native
    categorical splits. Missing-indicator columns (if any) are passed through as 0/1 features."""
    flag_cols = list(flag_cols)
    if name == 'Gradient boosting':
        prep = ColumnTransformer([('cat', OrdinalEncoder(categories=[ALL_LEVELS[c] for c in PREDICTORS]), PREDICTORS),
                                  ('flags', 'passthrough', flag_cols)])
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3, early_stopping=False,
                                             categorical_features=[True] * len(PREDICTORS) + [False] * len(flag_cols),
                                             random_state=random_state)
    else:
        prep = ColumnTransformer([('cat', OneHotEncoder(categories=[ALL_LEVELS[c] for c in PREDICTORS],
                                                        handle_unknown='ignore'), PREDICTORS),
                                  ('flags', 'passthrough', flag_cols)])
        if name == 'Logistic regression':
            clf = LogisticRegression(max_iter=2000)
        elif name == 'Random forest':
            clf = RandomForestClassifier(n_estimators=200, min_weight_fraction_leaf=0.0005, max_features='sqrt',
                                         max_samples=0.3, n_jobs=-1, random_state=random_state)
        else:
            raise ValueError(name)
    return Pipeline([('prep', prep), ('clf', clf)])


def fit_model(model, X, y, w):
    w = np.asarray(w, float)
    return model.fit(X, y, clf__sample_weight=w / w.mean())


# ----------------------------------------------------------------------------------------------
# Metrics (all weighted by count)
# ----------------------------------------------------------------------------------------------
def weighted_auc(y, p, weights):
    """ROC-AUC with frequency weights; `weights` may be a matrix of bootstrap weights (one row per replicate).
    Tied predictions count one half, as in the Mann-Whitney statistic."""
    y, p = np.asarray(y), np.asarray(p)
    W = np.atleast_2d(np.asarray(weights, float))
    order = np.argsort(p, kind='mergesort')
    ps, ys, Ws = p[order], y[order], W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    pos = np.add.reduceat(Ws * ys, starts, axis=1)
    neg = np.add.reduceat(Ws * (1 - ys), starts, axis=1)
    neg_below = np.cumsum(neg, axis=1) - neg
    auc = (pos * (neg_below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))
    return auc if np.ndim(weights) > 1 else auc[0]


def summary_metrics(y, p, w):
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w, float)
    return {'roc_auc': weighted_auc(y, p, w),
            'avg_precision': average_precision_score(y, p, sample_weight=w),
            'brier': brier_score_loss(y, p, sample_weight=w),
            'E/O': np.sum(w * p) / np.sum(w * y)}
