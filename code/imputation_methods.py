"""Data loading, simple imputation and model helpers for the BCSC Risk Estimation dataset.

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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

COLUMNS = ['menopaus', 'agegrp', 'density', 'race', 'hispanic', 'bmi', 'agefirst', 'nrelbc',
           'brstproc', 'lastmamm', 'surgmeno', 'hrt', 'invasive', 'cancer', 'training', 'count']
PREDICTORS = COLUMNS[:12]
UNKNOWN = 9
NOT_APPLICABLE = 8
POST_ONLY = ['surgmeno', 'hrt']
INDICATOR_SUFFIX = '_missing'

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
    """Mode imputation (stochastic=False), random hot-deck imputation (stochastic=True), or mode with 
    missingness indicator imputation (stochastic=False and indicators=True).

    With ``by='agegrp'`` the mode / donor distribution is computed within each age group (adjustment
    cell). All distributions are weighted by ``count``.

    With ``indicators=True`` the output also has one 0/1 column ``variable_missing`` for each
    imputable variable, equal to 1 where that answer was unknown before imputation
    ("not applicable" is not flagged). 
    """

    def __init__(self, by=None, stochastic=False, indicators=False):
        self.by, self.stochastic, self.indicators = by, stochastic, indicators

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
        flags = missing_mask(X).astype(int)  # recorded before anything is filled in
        meno_missing = (X['menopaus'] == UNKNOWN).to_numpy()
        self.fill(X, 'menopaus', meno_missing, rng)
        _resolve_post_only(X, meno_missing)
        for col in IMPUTABLE[1:]:
            self.fill(X, col, (X[col] == UNKNOWN).to_numpy(), rng)
        if self.indicators:
            for col in IMPUTABLE:
                X[col + INDICATOR_SUFFIX] = flags[col].to_numpy()
        return X


# ----------------------------------------------------------------------------------------------
# Prediction models
# ----------------------------------------------------------------------------------------------
def indicator_cols(X):
    """Names of the missingness-indicator columns in X (empty if there are none)."""
    return [c for c in X.columns if c.endswith(INDICATOR_SUFFIX)]


def make_model(name, random_state=5100, indicators=()):
    """Basic, untuned models. Logistic regression and random forest use one-hot encoding;
    gradient boosting uses native categorical splits."""

    indicators = list(indicators)
    cols = PREDICTORS + indicators
    cats = [ALL_LEVELS[c] for c in PREDICTORS] + [[0, 1]] * len(indicators)
    
    if name == 'Gradient boosting':
        enc = OrdinalEncoder(categories=cats)
        clf = HistGradientBoostingClassifier(categorical_features=[True] * len(cols),
                                             random_state=random_state)
    else:
        enc = OneHotEncoder(categories=cats, handle_unknown='ignore')
        if name == 'Logistic regression':
            clf = LogisticRegression(max_iter=1000)
        elif name == 'Random forest':
            clf = RandomForestClassifier(n_estimators=100, min_weight_fraction_leaf=0.0005, max_samples=0.3,
                                         n_jobs=-1, random_state=random_state)
        else:
            raise ValueError(name)
    prep = ColumnTransformer([('enc', enc, cols)])
    return Pipeline([('prep', prep), ('clf', clf)])


def fit_model(model, X, y, w):
    w = np.asarray(w, float)
    return model.fit(X, y, clf__sample_weight=w / w.mean())
