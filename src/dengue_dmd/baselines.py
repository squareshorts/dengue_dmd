from __future__ import annotations

import numpy as np


def apply_transform(vector: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    if transform == 'identity':
        return values.copy()
    if transform == 'log1p':
        return np.log1p(np.clip(values, a_min=0.0, a_max=None))
    raise ValueError(f'Unsupported transform: {transform}')


def invert_transform(vector: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    if transform == 'identity':
        return np.clip(values, a_min=0.0, a_max=None)
    if transform == 'log1p':
        return np.clip(np.expm1(values), a_min=0.0, a_max=None)
    raise ValueError(f'Unsupported transform: {transform}')


def r2_by_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    scores = np.zeros(observed.shape[0], dtype=float)
    for idx in range(observed.shape[0]):
        mask = np.isfinite(predicted[idx])
        y = observed[idx, mask]
        yhat = predicted[idx, mask]
        if y.size == 0:
            scores[idx] = np.nan
            continue
        ss_tot = np.sum((y - y.mean()) ** 2)
        if ss_tot == 0.0:
            scores[idx] = 0.0
            continue
        scores[idx] = 1.0 - (np.sum((y - yhat) ** 2) / ss_tot)
    return scores


def rmse_by_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    scores = np.zeros(observed.shape[0], dtype=float)
    for idx in range(observed.shape[0]):
        mask = np.isfinite(predicted[idx])
        y = observed[idx, mask]
        yhat = predicted[idx, mask]
        if y.size == 0:
            scores[idx] = np.nan
            continue
        scores[idx] = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return scores


def corr_by_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    scores = np.zeros(observed.shape[0], dtype=float)
    for idx in range(observed.shape[0]):
        mask = np.isfinite(predicted[idx])
        y = observed[idx, mask]
        yhat = predicted[idx, mask]
        if y.size < 2 or np.allclose(y.std(), 0.0) or np.allclose(yhat.std(), 0.0):
            scores[idx] = np.nan
            continue
        scores[idx] = float(np.corrcoef(y, yhat)[0, 1])
    return scores


def seasonal_climatology_next(train: np.ndarray, target_week: int, seasonal_period: int = 52) -> np.ndarray:
    train = np.asarray(train, dtype=float)
    if train.ndim != 2:
        raise ValueError('Expected a 2D matrix of shape locations x time.')
    prediction = np.zeros(train.shape[0], dtype=float)
    offsets = np.arange(train.shape[1]) % seasonal_period
    target_offset = (target_week - 1) % seasonal_period
    mask = offsets == target_offset
    for idx in range(train.shape[0]):
        row = train[idx]
        if np.any(mask):
            prediction[idx] = float(np.mean(row[mask]))
        else:
            prediction[idx] = float(np.mean(row))
    return prediction


def seasonal_naive_next(train: np.ndarray, seasonal_period: int = 52) -> np.ndarray:
    train = np.asarray(train, dtype=float)
    if train.ndim != 2:
        raise ValueError('Expected a 2D matrix of shape locations x time.')
    prediction = np.full(train.shape[0], np.nan, dtype=float)
    if train.shape[1] >= seasonal_period:
        prediction[:] = train[:, -seasonal_period]
    return prediction


def _harmonic_features(index: int, harmonics: int = 2, seasonal_period: float = 52.0) -> np.ndarray:
    features = [1.0, index / seasonal_period]
    for harmonic in range(1, harmonics + 1):
        angle = 2.0 * np.pi * harmonic * index / seasonal_period
        features.extend([np.sin(angle), np.cos(angle)])
    return np.asarray(features, dtype=float)


def _ridge_solve(design: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    gram = design.T @ design
    penalty = np.eye(gram.shape[0], dtype=float) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ target)


def harmonic_regression_next(
    train: np.ndarray,
    step_index: int,
    harmonics: int = 2,
    seasonal_period: float = 52.0,
    alpha: float = 1e-6,
    transform: str = 'log1p',
) -> np.ndarray:
    train = np.asarray(train, dtype=float)
    transformed = apply_transform(train, transform=transform)
    design = np.vstack([_harmonic_features(idx, harmonics=harmonics, seasonal_period=seasonal_period) for idx in range(train.shape[1])])
    next_features = _harmonic_features(step_index, harmonics=harmonics, seasonal_period=seasonal_period)
    prediction = np.zeros(train.shape[0], dtype=float)
    for row_idx in range(train.shape[0]):
        beta = _ridge_solve(design, transformed[row_idx], alpha=alpha)
        prediction[row_idx] = invert_transform(next_features @ beta, transform=transform)
    return prediction


def seasonal_autoregression_next(
    train: np.ndarray,
    step_index: int,
    lags: tuple[int, ...] = (1, 2, 3, 52),
    harmonics: int = 2,
    seasonal_period: float = 52.0,
    alpha: float = 1e-4,
    transform: str = 'log1p',
) -> np.ndarray:
    train = np.asarray(train, dtype=float)
    transformed = apply_transform(train, transform=transform)
    prediction = np.zeros(train.shape[0], dtype=float)
    max_lag = max(lags)
    if train.shape[1] <= max_lag:
        return harmonic_regression_next(
            train=train,
            step_index=step_index,
            harmonics=harmonics,
            seasonal_period=seasonal_period,
            alpha=alpha,
            transform=transform,
        )

    for row_idx in range(train.shape[0]):
        row = transformed[row_idx]
        design_rows = []
        targets = []
        for idx in range(max_lag, row.size):
            features = _harmonic_features(idx, harmonics=harmonics, seasonal_period=seasonal_period).tolist()
            features.extend(float(row[idx - lag]) for lag in lags)
            design_rows.append(features)
            targets.append(float(row[idx]))
        design = np.asarray(design_rows, dtype=float)
        target = np.asarray(targets, dtype=float)
        beta = _ridge_solve(design, target, alpha=alpha)
        next_features = _harmonic_features(step_index, harmonics=harmonics, seasonal_period=seasonal_period).tolist()
        next_features.extend(float(row[row.size - lag]) for lag in lags)
        prediction[row_idx] = invert_transform(np.asarray(next_features, dtype=float) @ beta, transform=transform)
    return prediction
