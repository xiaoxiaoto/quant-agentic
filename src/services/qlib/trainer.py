"""Qlib 训练器：LightGBM/Ridge 拟合、Robust Z-Score 归一化、Purged Walk-Forward 滚动验证与概率/LCB 校准。"""

from __future__ import annotations

import heapq
import statistics
import sys
from datetime import datetime
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from src.agents.qlib import QlibAgent
from src.contracts.domains.qlib import QlibWindowMode
from src.contracts.schemas.model import WalkForwardFoldReport


class QlibTrainer:
    """负责 Qlib 窗口拟合、时间切分校准与 Purged Walk-Forward 样本外滚动评估。"""

    @staticmethod
    def _fit_robust_zscore(train_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """仅在训练折内拟合中位数与 MAD 尺度（1.4826 * MAD），杜绝跨折信息泄漏。"""
        medians = np.nanmedian(train_x, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(np.isfinite(train_x), train_x, medians)
        mad = np.median(np.abs(filled - medians), axis=0) * 1.4826
        stds = np.std(filled, axis=0)
        scales = np.where(mad > 1e-12, mad, np.where(stds > 1e-12, stds, 1.0))
        return medians, scales

    @staticmethod
    def _transform_robust_zscore(
        x: np.ndarray,
        medians: np.ndarray,
        scales: np.ndarray,
        *,
        clip: float = 3.0,
    ) -> np.ndarray:
        filled = np.where(np.isfinite(x), x, medians)
        normed = (filled - medians) / np.where(scales > 1e-12, scales, 1.0)
        return np.clip(normed, -clip, clip)

    @staticmethod
    def _train_lgb_pair(
        train_x: np.ndarray,
        train_y: np.ndarray,
        feature_names: list[str],
        num_boost_round: int,
        *,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        num_leaves: int = 12,
        min_data_in_leaf: int = 5,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 0.8,
    ) -> tuple[lgb.Booster, lgb.Booster]:
        params = {
            "verbosity": -1,
            "num_threads": 1 if sys.platform == "darwin" else 2,
            "seed": 42,
            "deterministic": True,
            "force_col_wise": True,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "learning_rate": learning_rate,
            "lambda_l1": reg_alpha,
            "lambda_l2": reg_lambda,
            "feature_fraction": feature_fraction,
            "bagging_fraction": bagging_fraction,
            "bagging_freq": 1 if bagging_fraction < 1.0 else 0,
        }
        regressor = lgb.train(
            {**params, "objective": "regression"},
            lgb.Dataset(train_x, label=train_y, feature_name=feature_names),
            num_boost_round=num_boost_round,
        )
        classifier = lgb.train(
            {**params, "objective": "binary"},
            lgb.Dataset(train_x, label=(train_y > 0).astype(int), feature_name=feature_names),
            num_boost_round=num_boost_round,
        )
        return regressor, classifier

    @staticmethod
    def _fit_ridge_model(
        train_x: np.ndarray,
        train_y: np.ndarray,
        alpha: float = 1.0,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        means = np.nanmean(train_x, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        filled = np.where(np.isfinite(train_x), train_x, means)
        stds = np.std(filled, axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        norm_x = (filled - means) / safe_stds
        n_features = norm_x.shape[1]
        design = np.column_stack([norm_x, np.ones(len(norm_x), dtype=np.float64)])
        reg = np.eye(n_features + 1, dtype=np.float64) * alpha
        reg[-1, -1] = 0.0
        solution = np.linalg.solve(design.T @ design + reg, design.T @ train_y)
        return solution[:-1], float(solution[-1]), means, safe_stds

    @staticmethod
    def _predict_ridge(
        x: np.ndarray,
        weights: np.ndarray,
        intercept: float,
        means: np.ndarray,
        stds: np.ndarray,
    ) -> np.ndarray:
        filled = np.where(np.isfinite(x), x, means)
        norm_x = (filled - means) / stds
        return norm_x @ weights + intercept

    def fit_and_calibrate_with_boosters(
        self,
        rows: list[tuple[datetime, datetime, np.ndarray, float]],
        *,
        feature_names: list[str],
        model_type: Literal["lgb", "linear"],
        num_boost_round: int,
        confidence_level: float,
        use_robust_zscore: bool = False,
        lgb_learning_rate: float = 0.05,
        lgb_max_depth: int = 4,
        lgb_num_leaves: int = 12,
        lgb_min_data_in_leaf: int = 5,
        lgb_reg_alpha: float = 0.0,
        lgb_reg_lambda: float = 1.0,
        lgb_feature_fraction: float = 0.8,
        lgb_bagging_fraction: float = 0.8,
        ridge_alpha: float = 1.0,
    ) -> tuple[dict[str, Any], lgb.Booster | None, lgb.Booster | None]:
        """在单个窗口内执行严格时间切分、模型拟合与概率/LCB 校准，并返回内存 Booster 以便复用。"""
        split = int(len(rows) * 0.75)
        cal_rows = rows[split:]
        if len(cal_rows) < 20:
            raise ValueError("每个持有期至少需要 80 条有效样本（其中 20 条用于独立时间校准）")
        cal_start = cal_rows[0][0]
        train_rows = [row for row in rows[:split] if row[1] < cal_start]
        if len(train_rows) < 40:
            raise ValueError("剔除跨分割点标签后有效训练样本不足 40 条")

        train_x = np.vstack([row[2] for row in train_rows])
        train_y = np.asarray([row[3] for row in train_rows], dtype=np.float64)
        cal_x = np.vstack([row[2] for row in cal_rows])
        cal_y = np.asarray([row[3] for row in cal_rows], dtype=np.float64)
        if len(set((train_y > 0).tolist())) < 2 or len(set((cal_y > 0).tolist())) < 2:
            raise ValueError(
                "训练集与校准集必须各自包含盈利与亏损样本"
                f"（训练集盈利 {int((train_y > 0).sum())}/{len(train_y)}，"
                f"校准集盈利 {int((cal_y > 0).sum())}/{len(cal_y)}；"
                "可改用 gross 标签、延长持有期或扩大时间区间）"
            )

        robust_payload: dict[str, Any] = {}
        if use_robust_zscore:
            medians, scales = self._fit_robust_zscore(train_x)
            train_x = self._transform_robust_zscore(train_x, medians, scales)
            cal_x = self._transform_robust_zscore(cal_x, medians, scales)
            robust_payload = {
                "robust_medians": [float(v) for v in medians],
                "robust_scales": [float(v) for v in scales],
                "robust_clip": 3.0,
            }

        regressor: lgb.Booster | None = None
        classifier: lgb.Booster | None = None
        if model_type == "lgb":
            regressor, classifier = self._train_lgb_pair(
                train_x,
                train_y,
                feature_names,
                num_boost_round,
                learning_rate=lgb_learning_rate,
                max_depth=lgb_max_depth,
                num_leaves=lgb_num_leaves,
                min_data_in_leaf=lgb_min_data_in_leaf,
                reg_alpha=lgb_reg_alpha,
                reg_lambda=lgb_reg_lambda,
                feature_fraction=lgb_feature_fraction,
                bagging_fraction=lgb_bagging_fraction,
            )
            lgb_threads = 1 if sys.platform == "darwin" else 2
            cal_pred = np.asarray(regressor.predict(cal_x, num_threads=lgb_threads), dtype=np.float64)
            cal_scores = np.asarray(
                classifier.predict(cal_x, raw_score=True, num_threads=lgb_threads), dtype=np.float64
            )
            extra_payload: dict[str, Any] = {
                **robust_payload,
                "regressor": regressor.model_to_string(),
                "classifier": classifier.model_to_string(),
            }
        else:
            weights, intercept, means, stds = self._fit_ridge_model(train_x, train_y, alpha=ridge_alpha)
            cal_pred = self._predict_ridge(cal_x, weights, intercept, means, stds)
            cal_scores = cal_pred
            extra_payload = {
                **robust_payload,
                "weights": [float(v) for v in weights],
                "intercept": intercept,
                "feature_means": [float(v) for v in means],
                "feature_stds": [float(v) for v in stds],
            }

        trained_until = max(row[1] for row in train_rows)
        calibrated_until = max(row[1] for row in cal_rows)
        entry = QlibAgent.fit_calibration_entry(
            cal_predicted=cal_pred,
            cal_raw_scores=cal_scores,
            cal_actual=cal_y,
            confidence_level=confidence_level,
            training_count=len(train_rows),
            purged_count=split - len(train_rows),
            trained_until=trained_until,
            calibrated_until=calibrated_until,
            extra_payload=extra_payload,
        )
        return entry, regressor, classifier

    def fit_and_calibrate_window(
        self,
        rows: list[tuple[datetime, datetime, np.ndarray, float]],
        *,
        feature_names: list[str],
        model_type: Literal["lgb", "linear"],
        num_boost_round: int,
        confidence_level: float,
        use_robust_zscore: bool = False,
        lgb_learning_rate: float = 0.05,
        lgb_max_depth: int = 4,
        lgb_num_leaves: int = 12,
        lgb_min_data_in_leaf: int = 5,
        lgb_reg_alpha: float = 0.0,
        lgb_reg_lambda: float = 1.0,
        lgb_feature_fraction: float = 0.8,
        lgb_bagging_fraction: float = 0.8,
        ridge_alpha: float = 1.0,
    ) -> dict[str, Any]:
        """在单个窗口内执行拟合与校准并仅返回序列化产物条目。"""
        entry, _, _ = self.fit_and_calibrate_with_boosters(
            rows,
            feature_names=feature_names,
            model_type=model_type,
            num_boost_round=num_boost_round,
            confidence_level=confidence_level,
            use_robust_zscore=use_robust_zscore,
            lgb_learning_rate=lgb_learning_rate,
            lgb_max_depth=lgb_max_depth,
            lgb_num_leaves=lgb_num_leaves,
            lgb_min_data_in_leaf=lgb_min_data_in_leaf,
            lgb_reg_alpha=lgb_reg_alpha,
            lgb_reg_lambda=lgb_reg_lambda,
            lgb_feature_fraction=lgb_feature_fraction,
            lgb_bagging_fraction=lgb_bagging_fraction,
            ridge_alpha=ridge_alpha,
        )
        return entry

    def walk_forward_horizon(
        self,
        rows: list[tuple[datetime, datetime, np.ndarray, float]],
        *,
        feature_names: list[str],
        model_type: Literal["lgb", "linear"],
        n_splits: int,
        num_boost_round: int,
        confidence_level: float,
        window_mode: QlibWindowMode = "expanding",
        train_window_bars: int | None = None,
        step_bars: int | None = None,
        use_robust_zscore: bool = False,
        lgb_learning_rate: float = 0.05,
        lgb_max_depth: int = 4,
        lgb_num_leaves: int = 12,
        lgb_min_data_in_leaf: int = 5,
        lgb_reg_alpha: float = 0.0,
        lgb_reg_lambda: float = 1.0,
        lgb_feature_fraction: float = 0.8,
        lgb_bagging_fraction: float = 0.8,
        ridge_alpha: float = 1.0,
    ) -> tuple[list[WalkForwardFoldReport], dict[str, float], list[tuple[datetime, float, float, float, float]]]:
        """执行单持有期的 Purged Walk-Forward 滚动样本外验证。"""
        total = len(rows)
        folds: list[WalkForwardFoldReport] = []
        oos_predictions: list[tuple[datetime, float, float, float, float]] = []
        if total < 90:
            return folds, {}, oos_predictions

        slices: list[tuple[int, int, int]] = []
        win_size = 80
        if window_mode == "rolling":
            win_size = min(train_window_bars or max(80, int(total * 0.5)), total - 10)
            win_size = max(80, win_size)
            step = max(10, step_bars or max(10, (total - win_size) // max(1, n_splits)))
            cursor = win_size
            pending_ends = [row[1] for row in rows[:cursor]]
            heapq.heapify(pending_ends)
            matured = 0
            while cursor < total:
                test_start_at = rows[cursor][0]
                while pending_ends and pending_ends[0] < test_start_at:
                    heapq.heappop(pending_ends)
                    matured += 1
                if matured >= 80:
                    break
                heapq.heappush(pending_ends, rows[cursor][1])
                cursor += 1
            while cursor < total:
                test_end = min(total, cursor + step)
                slices.append((0, cursor, test_end))
                cursor = test_end
        else:
            min_train = max(80, int(total * 0.5))
            oos_total = total - min_train
            fold_size = max(1, oos_total // n_splits)
            for fold_idx in range(n_splits):
                test_start = min_train + fold_idx * fold_size
                test_end = total if fold_idx == n_splits - 1 else min(total, test_start + fold_size)
                if test_start >= test_end:
                    break
                slices.append((0, test_start, test_end))

        eligible_train: list[tuple[datetime, datetime, np.ndarray, float]]
        for train_start, test_start, test_end in slices:
            test_rows = rows[test_start:test_end]
            test_start_at = test_rows[0][0]
            if window_mode == "rolling":
                eligible_train = []
                for idx in range(test_start - 1, train_start - 1, -1):
                    row = rows[idx]
                    if row[1] < test_start_at:
                        eligible_train.append(row)
                        if len(eligible_train) == win_size:
                            break
                eligible_train.reverse()
            else:
                eligible_train = [row for row in rows[train_start:test_start] if row[1] < test_start_at]
            if len(eligible_train) < 80:
                continue
            try:
                entry, reg, clf = self.fit_and_calibrate_with_boosters(
                    eligible_train,
                    feature_names=feature_names,
                    model_type=model_type,
                    num_boost_round=num_boost_round,
                    confidence_level=confidence_level,
                    use_robust_zscore=use_robust_zscore,
                    lgb_learning_rate=lgb_learning_rate,
                    lgb_max_depth=lgb_max_depth,
                    lgb_num_leaves=lgb_num_leaves,
                    lgb_min_data_in_leaf=lgb_min_data_in_leaf,
                    lgb_reg_alpha=lgb_reg_alpha,
                    lgb_reg_lambda=lgb_reg_lambda,
                    lgb_feature_fraction=lgb_feature_fraction,
                    lgb_bagging_fraction=lgb_bagging_fraction,
                    ridge_alpha=ridge_alpha,
                )
            except ValueError:
                continue

            test_x = np.vstack([row[2] for row in test_rows])
            test_y = np.asarray([row[3] for row in test_rows], dtype=np.float64)
            if "robust_medians" in entry and "robust_scales" in entry:
                test_x = self._transform_robust_zscore(
                    test_x,
                    np.asarray(entry["robust_medians"], dtype=np.float64),
                    np.asarray(entry["robust_scales"], dtype=np.float64),
                    clip=float(entry.get("robust_clip", 3.0)),
                )
            if model_type == "lgb":
                reg_model = reg if reg is not None else lgb.Booster(model_str=entry["regressor"])
                clf_model = clf if clf is not None else lgb.Booster(model_str=entry["classifier"])
                lgb_threads = 1 if sys.platform == "darwin" else 2
                preds = np.asarray(reg_model.predict(test_x, num_threads=lgb_threads), dtype=np.float64)
                raw_scores = np.asarray(
                    clf_model.predict(test_x, raw_score=True, num_threads=lgb_threads), dtype=np.float64
                )
            else:
                preds = self._predict_ridge(
                    test_x,
                    np.asarray(entry["weights"], dtype=np.float64),
                    float(entry["intercept"]),
                    np.asarray(entry["feature_means"], dtype=np.float64),
                    np.asarray(entry["feature_stds"], dtype=np.float64),
                )
                raw_scores = preds

            probs = expit(float(entry["probability_slope"]) * raw_scores + float(entry["probability_intercept"]))
            bound = float(entry["residual_bound"])
            lcbs = preds - bound
            actual_pos = (test_y > 0).astype(np.float64)

            for idx, row in enumerate(test_rows):
                oos_predictions.append(
                    (row[0], float(preds[idx]), float(probs[idx]), float(lcbs[idx]), float(test_y[idx]))
                )

            folds.append(
                WalkForwardFoldReport(
                    fold_index=len(folds) + 1,
                    train_count=int(entry["training_count"]),
                    test_count=len(test_rows),
                    test_start_at=test_rows[0][0],
                    test_end_at=test_rows[-1][0],
                    mae=round(float(np.mean(np.abs(preds - test_y))), 6),
                    directional_accuracy=round(float(np.mean((preds > 0) == (test_y > 0))), 4),
                    brier_score=round(float(np.mean((probs - actual_pos) ** 2)), 6),
                    mean_predicted_return=round(float(np.mean(preds)), 6),
                    mean_actual_return=round(float(np.mean(test_y)), 6),
                    lcb_coverage=round(float(np.mean(test_y >= lcbs)), 4),
                )
            )

        summary: dict[str, float] = {}
        if folds:
            summary = {
                "valid_folds": float(len(folds)),
                "avg_mae": round(statistics.mean(f.mae for f in folds), 6),
                "avg_directional_accuracy": round(statistics.mean(f.directional_accuracy for f in folds), 4),
                "avg_brier_score": round(statistics.mean(f.brier_score for f in folds), 6),
                "avg_lcb_coverage": round(statistics.mean(f.lcb_coverage for f in folds), 4),
            }
        return folds, summary, oos_predictions
