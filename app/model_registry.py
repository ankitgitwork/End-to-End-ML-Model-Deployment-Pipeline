"""
Model registry: handles saving/loading trained models with version
metadata (training date, feature schema, validation metrics) so the API
always knows exactly which model version served a given prediction, and
so multiple model versions can coexist on disk without collisions.
"""
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Optional

import joblib

from app.config import settings


@dataclass
class ModelMetadata:
    version: str
    trained_at: str
    feature_names: List[str]
    model_type: str
    metrics: dict


class ModelRegistry:
    def __init__(self, models_dir: str = None):
        self.models_dir = models_dir or settings.models_dir
        os.makedirs(self.models_dir, exist_ok=True)

    def _paths(self, version: str):
        model_path = os.path.join(self.models_dir, f"model_{version}.joblib")
        meta_path = os.path.join(self.models_dir, f"model_{version}.meta.json")
        return model_path, meta_path

    def save(self, model, feature_names: List[str], model_type: str, metrics: dict) -> ModelMetadata:
        version = datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
        metadata = ModelMetadata(
            version=version,
            trained_at=datetime.now(timezone.utc).isoformat(),
            feature_names=feature_names,
            model_type=model_type,
            metrics=metrics,
        )

        model_path, meta_path = self._paths(version)
        joblib.dump(model, model_path)
        with open(meta_path, "w") as f:
            json.dump(asdict(metadata), f, indent=2)

        self._update_latest_pointer(version)
        return metadata

    def _update_latest_pointer(self, version: str):
        pointer_path = os.path.join(self.models_dir, "LATEST")
        with open(pointer_path, "w") as f:
            f.write(version)

    def latest_version(self) -> Optional[str]:
        pointer_path = os.path.join(self.models_dir, "LATEST")
        if not os.path.exists(pointer_path):
            return None
        with open(pointer_path) as f:
            return f.read().strip()

    def load(self, version: str = None):
        """Returns (model, metadata). Loads the latest version if none given."""
        version = version or self.latest_version()
        if version is None:
            raise FileNotFoundError("No trained model found in registry")

        model_path, meta_path = self._paths(version)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model artifact found for version {version}")

        model = joblib.load(model_path)
        with open(meta_path) as f:
            metadata = ModelMetadata(**json.load(f))

        return model, metadata

    def list_versions(self) -> List[str]:
        versions = [
            f[len("model_"):-len(".joblib")]
            for f in os.listdir(self.models_dir)
            if f.startswith("model_") and f.endswith(".joblib")
        ]
        return sorted(versions)
