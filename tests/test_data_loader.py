"""Basic tests for data loading and validation."""

from io import BytesIO

import pandas as pd
import pytest

from modules.data_loader import (
    DataLoadError,
    detect_duplicate_columns,
    get_column_types,
    load_dataset,
    validate_file_name,
)


def test_load_csv_without_modifying_original(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("age,city\n25,Delhi\n30,Mumbai\n", encoding="utf-8")

    original = pd.read_csv(csv_path)
    loaded = load_dataset(csv_path)

    pd.testing.assert_frame_equal(loaded, original)
    pd.testing.assert_frame_equal(original, pd.read_csv(csv_path))


def test_load_csv_bytes():
    loaded = load_dataset(b"id,value\n1,10\n2,20\n", filename="sample.csv")

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["id", "value"]


def test_load_xlsx():
    source = BytesIO()
    pd.DataFrame({"name": ["Ada", "Lin"], "score": [95, 88]}).to_excel(
        source,
        index=False,
        engine="openpyxl",
    )
    source.seek(0)

    loaded = load_dataset(source, filename="scores.xlsx")

    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["name", "score"]


def test_empty_csv_is_rejected(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")

    with pytest.raises(DataLoadError, match="empty"):
        load_dataset(csv_path)


def test_empty_dataframe_is_rejected():
    empty = pd.DataFrame(columns=["a", "b"])

    with pytest.raises(DataLoadError, match="no rows"):
        from modules.data_loader import validate_dataset

        validate_dataset(empty)


def test_duplicate_columns_are_detected():
    dataframe = pd.DataFrame([[1, 2, 3]], columns=["value", "value", "other"])

    assert detect_duplicate_columns(dataframe) == ["value"]

    with pytest.raises(DataLoadError, match="Duplicate column names"):
        from modules.data_loader import validate_dataset

        validate_dataset(dataframe)


def test_unsupported_extension_is_rejected():
    with pytest.raises(DataLoadError, match="Unsupported file type"):
        validate_file_name("data.json")


def test_column_types_are_reported():
    dataframe = pd.DataFrame({"number": [1, 2], "category": ["a", "b"]})

    column_types = get_column_types(dataframe)

    assert "number" in column_types
    assert "category" in column_types
