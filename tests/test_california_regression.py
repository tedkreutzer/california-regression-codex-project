"""Unit tests for the California Housing regression analysis."""

import json
from pathlib import Path

import pandas as pd

from src import cli
from src.california_regression import (
    OUTPUT_CSV_TABLES,
    TARGET_COLUMN,
    build_models,
    evaluate_model,
    export_output_csvs_to_postgres,
    load_data,
    run_analysis,
    split_features_target,
)


class ConstantModel:
    """Simple model used to test evaluation metrics."""

    def predict(self, X):
        return [1.0 for _ in range(len(X))]


def test_load_data_contains_expected_target():
    df = load_data()

    assert isinstance(df, pd.DataFrame)
    assert TARGET_COLUMN in df.columns
    assert len(df) > 0


def test_split_features_target_removes_target():
    df = load_data()
    X, y = split_features_target(df)

    assert TARGET_COLUMN not in X.columns
    assert y.name == TARGET_COLUMN
    assert len(X) == len(y)


def test_build_models_contains_required_models():
    models = build_models()

    assert "Linear Regression" in models
    assert "Ridge Regression" in models
    assert "Lasso Regression" in models
    assert "Random Forest" in models


def test_evaluate_model_returns_expected_metrics():
    X_test = pd.DataFrame({"feature": [1, 2, 3]})
    y_test = pd.Series([1.0, 2.0, 3.0])

    result, predictions = evaluate_model("Constant", ConstantModel(), X_test, y_test)

    assert result["model"] == "Constant"
    assert "mae" in result
    assert "mse" in result
    assert "rmse" in result
    assert "r2" in result
    assert len(predictions) == len(y_test)


def test_run_analysis_creates_core_outputs(tmp_path: Path):
    summary = run_analysis(output_dir=tmp_path)

    required_files = [
        "model_comparison.csv",
        "cross_validation_results.csv",
        "linear_coefficients.csv",
        "analysis_summary.json",
        "correlation_heatmap.png",
        "predicted_vs_actual.png",
        "residual_plot.png",
    ]

    for file_name in required_files:
        assert (tmp_path / file_name).exists()

    assert summary["target"] == TARGET_COLUMN
    assert "best_test_model" in summary


def test_cli_main_prints_summary_and_uses_output_dir(monkeypatch, capsys, tmp_path: Path):
    summary = {
        "best_test_model": "Random Forest",
        "target": TARGET_COLUMN,
        "test_results": [],
    }

    def fake_run_analysis(output_dir: Path):
        assert output_dir == tmp_path
        return summary

    monkeypatch.setattr(cli, "run_analysis", fake_run_analysis)

    exit_code = cli.main(
        ["--output-dir", str(tmp_path), "--print-summary-json"]
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Best test model: Random Forest" in captured.out
    assert f"Output directory: {tmp_path}" in captured.out
    assert json.dumps(summary, indent=2) in captured.out


def test_cli_dry_run_prints_planned_outputs(monkeypatch, capsys, tmp_path: Path):
    def fail_run_analysis(output_dir: Path):
        raise AssertionError(f"run_analysis should not be called for dry runs: {output_dir}")

    monkeypatch.setattr(cli, "run_analysis", fail_run_analysis)

    exit_code = cli.main(["--output-dir", str(tmp_path), "--dry-run"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Dry run: the analysis was not executed." in captured.out
    assert f"Output directory: {tmp_path}" in captured.out
    assert str(tmp_path / "model_comparison.csv") in captured.out
    assert str(tmp_path / "residual_plot.png") in captured.out


def test_cli_dry_run_prints_postgres_tables(monkeypatch, capsys, tmp_path: Path):
    def fail_run_analysis(output_dir: Path):
        raise AssertionError(f"run_analysis should not be called for dry runs: {output_dir}")

    monkeypatch.setattr(cli, "run_analysis", fail_run_analysis)

    exit_code = cli.main(
        [
            "--output-dir",
            str(tmp_path),
            "--dry-run",
            "--postgres-dsn",
            "postgresql://localhost/test_db",
            "--postgres-schema",
            "analytics",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Planned PostgreSQL tables:" in captured.out
    assert "- analytics.model_comparison" in captured.out
    assert "- analytics.linear_coefficients" in captured.out


def test_cli_main_exports_csvs_to_postgres(monkeypatch, capsys, tmp_path: Path):
    summary = {
        "best_test_model": "Random Forest",
        "target": TARGET_COLUMN,
        "test_results": [],
    }

    def fake_run_analysis(output_dir: Path):
        assert output_dir == tmp_path
        for file_name in OUTPUT_CSV_TABLES.values():
            (tmp_path / file_name).write_text("col\n1\n", encoding="utf-8")
        return summary

    def fake_export_output_csvs_to_postgres(output_dir: Path, dsn: str, schema: str):
        assert output_dir == tmp_path
        assert dsn == "postgresql://localhost/test_db"
        assert schema == "analytics"
        return ["analytics.model_comparison", "analytics.cross_validation_results"]

    monkeypatch.setattr(cli, "run_analysis", fake_run_analysis)
    monkeypatch.setattr(
        cli,
        "export_output_csvs_to_postgres",
        fake_export_output_csvs_to_postgres,
    )

    exit_code = cli.main(
        [
            "--output-dir",
            str(tmp_path),
            "--postgres-dsn",
            "postgresql://localhost/test_db",
            "--postgres-schema",
            "analytics",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "PostgreSQL export completed:" in captured.out
    assert "- analytics.model_comparison" in captured.out


def test_export_output_csvs_to_postgres_recreates_tables(monkeypatch, tmp_path: Path):
    (tmp_path / "model_comparison.csv").write_text(
        "model,rmse\nRandom Forest,0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "cross_validation_results.csv").write_text(
        "model,cv_rmse_mean\nRandom Forest,0.6\n",
        encoding="utf-8",
    )
    (tmp_path / "linear_coefficients.csv").write_text(
        "feature,coefficient\nMedInc,0.8\n",
        encoding="utf-8",
    )

    executed = []
    inserted = []

    class FakeCursor:
        def execute(self, query, params=None):
            executed.append((query, params))

        def executemany(self, query, params_seq):
            inserted.append((query, list(params_seq)))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeConnection:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            executed.append(("commit", None))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "src.california_regression.psycopg.connect",
        lambda dsn: FakeConnection(),
    )

    exported_tables = export_output_csvs_to_postgres(
        output_dir=tmp_path,
        dsn="postgresql://localhost/test_db",
        schema="analytics",
    )

    assert exported_tables == [
        "analytics.model_comparison",
        "analytics.cross_validation_results",
        "analytics.linear_coefficients",
    ]
    assert len(inserted) == 3
    assert inserted[0][1] == [("Random Forest", 0.5)]
