from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
from tensorflow import keras

from app.schemas.predict import ModelKey


NOT_TEXT_IMAGE_MESSAGE = "IMAGE IS NOT TEXT"


@dataclass
class ModelBundle:
    feature_extractor: keras.Model
    scaler: object
    classifier: object
    lock: threading.Lock


@dataclass
class ScreeningBundle:
    feature_extractor: keras.Model
    classifier: object
    lock: threading.Lock


class InferenceError(Exception):
    pass


class ModelManager:
    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root
        self.screening_root = self.model_root / "Two-Stage"
        self._screening: ScreeningBundle | None = None
        self._models: dict[ModelKey, ModelBundle] = {}
        self._errors: dict[ModelKey, str] = {}

    def model_dir(self, model_key: ModelKey) -> Path:
        return self.model_root / model_key.value

    def _resolve_artifact(
        self,
        base: Path,
        preferred_names: list[str],
        glob_patterns: list[str],
    ) -> Path | None:
        for name in preferred_names:
            candidate = base / name
            if candidate.exists():
                return candidate

        for pattern in glob_patterns:
            matches = sorted(base.glob(pattern))
            if matches:
                return matches[0]

        return None

    def load_model(self, model_key: ModelKey) -> None:
        base = self.model_dir(model_key)

        if model_key == ModelKey.word_en:
            extractor_names = [
                "word_feature_extractor.keras",
                "feature_extractor.keras",
                "word_feature_extractor.h5",
                "feature_extractor.h5",
            ]
            scaler_names = ["word_scaler.pkl", "scaler.pkl"]
            classifier_names = ["word_dysgraphia_logreg.pkl", "dysgraphia_logreg.pkl"]
            extractor_globs = ["*word*feature*extractor*.keras", "*feature_extractor*.keras", "*word*feature*extractor*.h5", "*feature_extractor*.h5"]
            scaler_globs = ["*word*scaler*.pkl", "*scaler*.pkl"]
            classifier_globs = ["*word*logreg*.pkl", "*logreg*.pkl"]
        elif model_key == ModelKey.word_ur:
            extractor_names = [
                "word_feature_extractor_urdu.keras",
                "word_feature_extractor.keras",
                "feature_extractor_urdu.keras",
                "feature_extractor.keras",
                "word_feature_extractor_urdu.h5",
                "word_feature_extractor.h5",
                "feature_extractor_urdu.h5",
                "feature_extractor.h5",
            ]
            scaler_names = ["word_scaler_urdu.pkl", "scaler_urdu.pkl", "word_scaler.pkl", "scaler.pkl"]
            classifier_names = [
                "word_dysgraphia_logreg_urdu.pkl",
                "dysgraphia_logreg_urdu.pkl",
                "word_dysgraphia_logreg.pkl",
                "dysgraphia_logreg.pkl",
            ]
            extractor_globs = ["*urdu*feature*extractor*.keras", "*word*feature*extractor*.keras", "*feature_extractor*.keras", "*urdu*feature*extractor*.h5", "*word*feature*extractor*.h5", "*feature_extractor*.h5"]
            scaler_globs = ["*urdu*scaler*.pkl", "*word*scaler*.pkl", "*scaler*.pkl"]
            classifier_globs = ["*urdu*logreg*.pkl", "*word*logreg*.pkl", "*logreg*.pkl"]
        elif model_key == ModelKey.sentence_ur:
            extractor_names = ["feature_extractor_urdu.keras", "feature_extractor.keras", "feature_extractor_urdu.h5", "feature_extractor.h5"]
            scaler_names = ["scaler_urdu.pkl", "scaler.pkl"]
            classifier_names = ["dysgraphia_logreg_urdu.pkl", "dysgraphia_logreg.pkl"]
            extractor_globs = ["*urdu*feature*extractor*.keras", "*feature_extractor*.keras", "*urdu*feature*extractor*.h5", "*feature_extractor*.h5"]
            scaler_globs = ["*urdu*scaler*.pkl", "*scaler*.pkl"]
            classifier_globs = ["*urdu*logreg*.pkl", "*logreg*.pkl"]
        else:
            extractor_names = ["feature_extractor.keras", "feature_extractor.h5"]
            scaler_names = ["scaler.pkl"]
            classifier_names = ["dysgraphia_logreg.pkl"]
            extractor_globs = ["*feature_extractor*.keras", "*feature_extractor*.h5"]
            scaler_globs = ["*scaler*.pkl"]
            classifier_globs = ["*logreg*.pkl"]

        extractor_path = self._resolve_artifact(
            base,
            preferred_names=extractor_names,
            glob_patterns=extractor_globs,
        )
        scaler_path = self._resolve_artifact(
            base,
            preferred_names=scaler_names,
            glob_patterns=scaler_globs,
        )
        classifier_path = self._resolve_artifact(
            base,
            preferred_names=classifier_names,
            glob_patterns=classifier_globs,
        )

        missing = []
        if extractor_path is None:
            missing.append("feature_extractor.h5 or feature_extractor.keras")
        if scaler_path is None:
            missing.append("scaler.pkl")
        if classifier_path is None:
            missing.append("dysgraphia_logreg.pkl")

        if missing:
            raise FileNotFoundError(
                f"Missing artifact(s) in {base}: {', '.join(missing)}"
            )

        feature_extractor = keras.models.load_model(extractor_path, compile=False)
        scaler = joblib.load(scaler_path)
        classifier = joblib.load(classifier_path)
        self._models[model_key] = ModelBundle(
            feature_extractor=feature_extractor,
            scaler=scaler,
            classifier=classifier,
            lock=threading.Lock(),
        )

    def load_screening_model(self) -> None:
        base = self.screening_root
        extractor_path = self._resolve_artifact(
            base,
            preferred_names=["efficientnet_feature_extractor.h5", "efficientnet_feature_extractor.keras"],
            glob_patterns=["*efficientnet*extractor*.h5", "*efficientnet*extractor*.keras"],
        )
        classifier_path = self._resolve_artifact(
            base,
            preferred_names=["sentence_detection_svm.joblib"],
            glob_patterns=["*sentence*detection*.joblib"],
        )

        missing = []
        if extractor_path is None:
            missing.append("efficientnet_feature_extractor.h5")
        if classifier_path is None:
            missing.append("sentence_detection_svm.joblib")

        if missing:
            raise FileNotFoundError(f"Missing screening artifact(s) in {base}: {', '.join(missing)}")

        feature_extractor = keras.models.load_model(extractor_path, compile=False)
        classifier = joblib.load(classifier_path)
        self._screening = ScreeningBundle(
            feature_extractor=feature_extractor,
            classifier=classifier,
            lock=threading.Lock(),
        )

    def _extract_confidence(self, classifier: object, features: np.ndarray, prediction: object) -> float | None:
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(features)[0]
            classes = list(classifier.classes_) if hasattr(classifier, "classes_") else None
            if classes and prediction in classes:
                prediction_index = classes.index(prediction)
                return float(probabilities[prediction_index])
            return float(np.max(probabilities))

        if hasattr(classifier, "decision_function"):
            score = classifier.decision_function(features)
            if np.ndim(score) == 1:
                value = float(score[0])
                return float(1.0 / (1.0 + np.exp(-value)))

            max_value = np.max(score[0])
            exp_scores = np.exp(score[0] - max_value)
            return float(np.max(exp_scores / np.sum(exp_scores)))

        return None

    def _classify_label_is_positive(self, label: object) -> bool:
        if isinstance(label, (int, np.integer)):
            return int(label) == 1

        if isinstance(label, (bool, np.bool_)):
            return bool(label)

        normalized = str(label).strip().lower()
        positive_labels = {
            "1",
            "true",
            "yes",
            "sentence",
            "sentence-based",
            "sentence_based",
            "sentencebase",
            "text",
            "text-based",
            "text_based",
        }
        return normalized in positive_labels

    def _fallback_text_gate(self, image: np.ndarray) -> dict[str, object]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]

        target_width = 800
        scale = target_width / max(width, 1)
        resized_height = max(1, int(height * scale))
        gray = cv2.resize(gray, (target_width, resized_height), interpolation=cv2.INTER_AREA)

        binary_ink = gray < 190
        ink_density = float(np.mean(binary_ink))
        row_ink_counts = binary_ink.sum(axis=1)
        col_ink_counts = binary_ink.sum(axis=0)

        if row_ink_counts.max() == 0:
            return {
                "is_irrelevant": True,
                "label": NOT_TEXT_IMAGE_MESSAGE,
                "confidence": 0.0,
                "source": "fallback",
                "raw_prediction": "no-ink",
            }

        ink_rows = np.where(row_ink_counts > 0)[0]
        ink_cols = np.where(col_ink_counts > 0)[0]
        if ink_rows.size > 0 and ink_cols.size > 0:
            bbox_height = int(ink_rows[-1] - ink_rows[0] + 1)
            bbox_width = int(ink_cols[-1] - ink_cols[0] + 1)
            aspect_ratio = bbox_width / max(bbox_height, 1)
        else:
            aspect_ratio = 0.0

        active_rows = row_ink_counts > (0.08 * row_ink_counts.max())
        padded = np.pad(active_rows.astype(np.int8), (1, 1), mode="constant")
        line_count = int(np.sum(np.diff(padded) == 1))

        looks_text_like = (
            ink_density >= 0.003
            and ink_density <= 0.65
            and ink_rows.size > 0
            and ink_cols.size > 0
            and (line_count >= 1 or aspect_ratio >= 0.15)
        )

        return {
            "is_irrelevant": not looks_text_like,
            "label": NOT_TEXT_IMAGE_MESSAGE if not looks_text_like else "Text-like image",
            "confidence": float(np.clip(ink_density * 10.0, 0.0, 1.0)),
            "source": "fallback",
            "raw_prediction": f"ink_density={ink_density:.4f}, aspect_ratio={aspect_ratio:.2f}, line_count={line_count}",
        }

    def screen_image(self, image: np.ndarray) -> dict[str, object]:
        bundle = self._screening
        if not bundle:
            return self._fallback_text_gate(image)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        batch = np.expand_dims(normalized, axis=0)

        with bundle.lock:
            features = bundle.feature_extractor.predict(batch, verbose=0)
            flat = features.reshape(1, -1)
            prediction = bundle.classifier.predict(flat)[0]

        confidence = self._extract_confidence(bundle.classifier, flat, prediction)
        is_relevant = self._classify_label_is_positive(prediction)

        if is_relevant:
            return {
                "is_irrelevant": False,
                "label": "Text-like image",
                "confidence": confidence if confidence is not None else 0.0,
                "source": "model",
                "raw_prediction": str(prediction),
            }

        if confidence is not None and confidence < 0.55:
            return self._fallback_text_gate(image)

        return self._fallback_text_gate(image)

    def preload_all(self) -> None:
        self._screening = None
        self._models.clear()
        self._errors.clear()

        try:
            self.load_screening_model()
        except Exception:
            self._screening = None

        for key in ModelKey:
            try:
                self.load_model(key)
            except Exception as exc:
                self._errors[key] = str(exc)

    def available_models(self) -> list[ModelKey]:
        return sorted(list(self._models.keys()), key=lambda k: k.value)

    def unavailable_models(self) -> dict[ModelKey, str]:
        return dict(sorted(self._errors.items(), key=lambda item: item[0].value))

    def predict(self, image: np.ndarray, model_key: ModelKey) -> float:
        bundle = self._models.get(model_key)
        if not bundle:
            message = self._errors.get(model_key, "Model is not loaded")
            raise InferenceError(
                f"Model '{model_key.value}' unavailable. Reason: {message}"
            )

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        batch = np.expand_dims(normalized, axis=0)

        with bundle.lock:
            features = bundle.feature_extractor.predict(batch, verbose=0)
            flat = features.reshape(1, -1)
            scaled = bundle.scaler.transform(flat)
            probability = float(bundle.classifier.predict_proba(scaled)[0][1])

        return probability

    def screen(self, image: np.ndarray) -> dict[str, object]:
        return self.screen_image(image)


def map_probability_to_label(probability: float) -> str:
    if probability > 0.7:
        return "YES - Dysgraphia"
    if probability < 0.3:
        return "NO - Normal"
    return "Uncertain"
