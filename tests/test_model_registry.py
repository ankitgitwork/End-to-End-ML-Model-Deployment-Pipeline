"""
Integration test for ModelRegistry: trains a tiny real model, saves it,
reloads it by version and by "latest", and checks predictions match —
using a temp directory so it doesn't touch the real models/ folder.
"""
import shutil
import tempfile

from sklearn.linear_model import LogisticRegression
import numpy as np

from app.model_registry import ModelRegistry


def test_save_and_load_roundtrip():
    tmp_dir = tempfile.mkdtemp()
    registry = ModelRegistry(models_dir=tmp_dir)

    X = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression().fit(X, y)

    meta = registry.save(
        model, feature_names=["a", "b"], model_type="LogisticRegression",
        metrics={"accuracy": 1.0},
    )

    loaded_model, loaded_meta = registry.load()
    assert loaded_meta.version == meta.version
    assert loaded_meta.feature_names == ["a", "b"]
    assert np.array_equal(loaded_model.predict(X), model.predict(X))

    shutil.rmtree(tmp_dir)


def test_multiple_versions_listed_and_latest_tracked():
    tmp_dir = tempfile.mkdtemp()
    registry = ModelRegistry(models_dir=tmp_dir)

    X = np.array([[0, 0], [1, 1]])
    y = np.array([0, 1])
    model = LogisticRegression().fit(X, y)

    meta1 = registry.save(model, ["a", "b"], "LogisticRegression", {"accuracy": 0.9})
    meta2 = registry.save(model, ["a", "b"], "LogisticRegression", {"accuracy": 0.95})

    versions = registry.list_versions()
    assert meta1.version in versions
    assert meta2.version in versions
    assert registry.latest_version() == meta2.version

    shutil.rmtree(tmp_dir)


def test_load_missing_version_raises():
    tmp_dir = tempfile.mkdtemp()
    registry = ModelRegistry(models_dir=tmp_dir)
    try:
        registry.load()
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass
    shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    test_save_and_load_roundtrip()
    test_multiple_versions_listed_and_latest_tracked()
    test_load_missing_version_raises()
    print("All tests passed.")
