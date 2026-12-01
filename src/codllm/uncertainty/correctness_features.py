"""Inference-time evidence for judging a frozen decoder's complete output."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from codllm.config import Config
from codllm.evaluation.provenance import cod_from_input, normalize_cod
from codllm.inference.decoding import parse_model_output
from codllm.uncertainty.end_of_training import _split_codes
from codllm.uncertainty.rc_curve import UNCERTAINTY_SIGNAL_NAMES

DECODER_FEATURES = (
    *UNCERTAINTY_SIGNAL_NAMES,
    "n_tokens",
    "n_codes",
    "empty_output",
    "malformed_output",
)
HISTORY_FEATURES = (
    "closest_similarity",
    "neighbor_count",
    "predicted_set_support",
    "weakest_code_support",
    "omitted_code_support",
    "no_neighbors",
    "log_min_code_count",
    "unseen_predicted_code",
)


def _code_sets(values: pd.Series, separator: str) -> pd.Series:
    """Split distinct raw values once, retaining invalid emitted tokens."""
    if values.isna().any() or any(
        not isinstance(value, str) for value in values.unique()
    ):
        raise ValueError("Expected text for every prediction or reference.")
    mapping = {
        value: frozenset(_split_codes(value, separator)) for value in values.unique()
    }
    return values.map(mapping)


def exact_set_targets(frame: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Compare the raw emitted and reference sets for each original record."""
    reference = _code_sets(frame[cfg.dataset_label_column], cfg.label_separator)
    if not reference.map(bool).all():
        raise ValueError("A correctness target requires a nonempty reference code set.")
    return (
        _code_sets(frame["prediction"], cfg.label_separator)
        .eq(reference)
        .to_numpy(dtype=bool)
    )


def model_phrases(frame: pd.DataFrame, cfg: Config) -> pd.Series:
    """Derive historical queries from the COD segment available to the decoder."""
    texts = frame[cfg.dataset_text_column]
    if texts.isna().any():
        raise ValueError("A scored record needs a model input string.")
    return texts.map(
        {text: normalize_cod(cod_from_input(text, cfg)) for text in texts.unique()}
    )


@dataclass
class HistoryIndex:
    """Private, distinct-phrase index built exclusively from original historical records."""

    positions: dict[str, int]
    distributions: list[Counter[frozenset[str]]]
    label_counts: Counter[str]
    vectorizer: TfidfVectorizer | None
    transposed: csr_matrix | None
    separator: str

    @classmethod
    def fit(cls, frame: pd.DataFrame, cfg: Config) -> HistoryIndex:
        """Aggregate repeated wording before fitting character n-grams."""
        if "data_role" in frame:
            frame = frame.loc[frame["data_role"].eq("historical")]
        if frame.empty:
            raise ValueError(
                "The correctness estimator requires original historical training records."
            )
        values = frame.groupby(
            [model_phrases(frame, cfg), cfg.dataset_label_column], sort=False
        ).size()
        codes_by_label = {
            label: frozenset(_split_codes(label, cfg.label_separator))
            for label in values.index.get_level_values(1).unique()
        }
        grouped: dict[str, Counter[frozenset[str]]] = defaultdict(Counter)
        label_counts: Counter[str] = Counter()
        for (phrase, label), count in values.items():
            codes = codes_by_label[label]
            if codes:
                for code in codes:
                    label_counts[code] += int(count)
                if phrase:
                    grouped[phrase][codes] += int(count)
        positions = {key: i for i, key in enumerate(sorted(grouped))}
        vectorizer = None
        transposed = None
        if any(len(key) >= 2 for key in positions):
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                max_features=cfg.baseline_max_features,
                lowercase=False,
                dtype=np.float32,
            )
            transposed = vectorizer.fit_transform(positions).T.tocsr()
        return cls(
            positions,
            [grouped[key] for key in positions],
            label_counts,
            vectorizer,
            transposed,
            cfg.label_separator,
        )

    def _neighbors(
        self, keys: list[str]
    ) -> dict[str, tuple[float, int, Counter, Counter]]:
        """Retrieve positive-similarity neighbors in bounded sparse batches with lexical tie breaking."""
        results = {}
        for start in range(0, len(keys), 32):
            batch = keys[start : start + 32]
            similarities = (
                self.vectorizer.transform(batch) @ self.transposed
                if self.vectorizer is not None
                else csr_matrix((len(batch), 0))
            )
            for i, key in enumerate(batch):
                begin, end = similarities.indptr[i : i + 2]
                ids = similarities.indices[begin:end]
                values = similarities.data[begin:end]
                keep = (ids != self.positions.get(key, -1)) & (values > 0)
                ids, values = ids[keep], values[keep]
                if len(ids) > 8:
                    cutoff = np.partition(values, len(values) - 8)[-8]
                    above = np.flatnonzero(values > cutoff)
                    tied = np.flatnonzero(values == cutoff)
                    remaining = 8 - len(above)
                    tied = tied[np.argpartition(ids[tied], remaining - 1)[:remaining]]
                    best = np.r_[above, tied]
                    ids, values = ids[best], values[best]
                sets: Counter[frozenset[str]] = Counter()
                codes: Counter[str] = Counter()
                total_similarity = float(values.sum(dtype=np.float64))
                for j in np.lexsort((ids, -values)):
                    votes = self.distributions[ids[j]]
                    weight = float(values[j]) / (total_similarity * votes.total())
                    for code_set, count in votes.items():
                        support = weight * count
                        sets[code_set] += support
                        for code in code_set:
                            codes[code] += support
                results[key] = (float(values.max(initial=0)), len(ids), sets, codes)
        return results

    def features(self, phrases: pd.Series, predictions: pd.Series) -> pd.DataFrame:
        """Measure support for the proposed set and its possible omissions."""
        keys = phrases.map({value: normalize_cod(value) for value in phrases.unique()})
        membership, pairs = pd.factorize(pd.MultiIndex.from_arrays([keys, predictions]))
        neighborhoods = self._neighbors(list(keys.unique()))
        sets = _code_sets(pd.Series(predictions.unique(), dtype=object), self.separator)
        emitted = dict(zip(predictions.unique(), sets, strict=True))
        rows = []
        for key, raw in pairs:
            closest, count, set_votes, code_votes = neighborhoods[key]
            codes = emitted[raw]
            frequency = min((self.label_counts[code] for code in codes), default=0)
            rows.append(
                (
                    closest,
                    count,
                    set_votes[codes],
                    min((code_votes[c] for c in codes), default=0),
                    max(
                        (v for c, v in code_votes.items() if c not in codes), default=0
                    ),
                    int(count == 0),
                    np.log1p(frequency),
                    int(bool(codes) and frequency == 0),
                )
            )
        features = pd.DataFrame(rows, columns=HISTORY_FEATURES)
        return features.iloc[membership].set_axis(predictions.index)


def feature_frame(
    frame: pd.DataFrame, cfg: Config, history: HistoryIndex
) -> pd.DataFrame:
    """Build the same gold-free inputs from scored records offline and at inference."""
    raw = frame["prediction"]
    codes = _code_sets(raw, cfg.label_separator)
    historical = history.features(model_phrases(frame, cfg), raw)
    decoder = frame.loc[:, [*UNCERTAINTY_SIGNAL_NAMES, "n_tokens"]].astype(float).copy()
    lengths = decoder["n_tokens"].to_numpy()
    if (
        not np.isfinite(lengths).all()
        or np.any(lengths < 0)
        or np.any(lengths != np.floor(lengths))
    ):
        raise ValueError("Generated token counts must be nonnegative integers.")
    decoder.loc[lengths == 0, list(UNCERTAINTY_SIGNAL_NAMES)] = 0
    if not np.isfinite(decoder.to_numpy()).all():
        raise ValueError("Nonempty generated sequences require finite decoder scores.")
    decoder["n_codes"] = codes.map(len)
    decoder["empty_output"] = decoder["n_codes"].eq(0)
    malformed = {
        value: bool(parse_model_output(value, cfg.label_separator).invalid_codes)
        for value in raw.unique()
    }
    decoder["malformed_output"] = raw.map(malformed)
    return pd.concat([decoder, historical], axis=1)
