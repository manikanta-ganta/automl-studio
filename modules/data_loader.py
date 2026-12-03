"""CSV and XLSX data loading and basic validation utilities."""

from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}


class DataLoadError(ValueError):
    """Raised when an uploaded dataset cannot be loaded safely."""


def validate_file_name(filename: str) -> str:
    """Validate a file name and return its normalized lower-case extension."""
    if not filename or not isinstance(filename, str):
        raise DataLoadError("A file name is required.")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DataLoadError(
            f"Unsupported file type '{extension or '(none)'}'. "
            f"Supported formats are: {supported}."
        )
    return extension


def detect_duplicate_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return duplicate column labels found in a dataframe."""
    duplicate_mask = dataframe.columns.duplicated(keep=False)
    return list(dict.fromkeys(str(column) for column in dataframe.columns[duplicate_mask]))


def validate_dataset(dataframe: pd.DataFrame) -> None:
    """Perform basic structural validation without modifying the dataframe."""
    if dataframe is None:
        raise DataLoadError("No dataset was provided.")
    if dataframe.shape[0] == 0:
        raise DataLoadError("The uploaded dataset has no rows.")
    if dataframe.shape[1] == 0:
        raise DataLoadError("The uploaded dataset has no columns.")

    duplicate_columns = detect_duplicate_columns(dataframe)
    if duplicate_columns:
        names = ", ".join(repr(name) for name in duplicate_columns)
        raise DataLoadError(
            "Duplicate column names are not supported. "
            f"Please rename these columns before upload: {names}."
        )


def load_dataset(
    file_source: Union[BinaryIO, bytes, bytearray, str, PathLike[str]],
    filename: str | None = None,
) -> pd.DataFrame:
    """Load a CSV or XLSX source into a dataframe and return an unchanged copy."""
    if filename is None:
        if hasattr(file_source, "name"):
            filename = str(getattr(file_source, "name"))
        elif isinstance(file_source, (str, PathLike)):
            filename = str(file_source)
        else:
            raise DataLoadError("A file name is required to determine the file format.")

    extension = validate_file_name(filename)

    try:
        if isinstance(file_source, (bytes, bytearray)):
            file_source = BytesIO(file_source)

        if extension == ".csv":
            dataframe = pd.read_csv(file_source)
        else:
            dataframe = pd.read_excel(file_source, engine="openpyxl")
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The uploaded file is empty.") from exc
    except Exception as exc:
        raise DataLoadError(f"Could not read '{filename}': {exc}") from exc

    validate_dataset(dataframe)
    return dataframe.copy(deep=True)


def get_column_types(dataframe: pd.DataFrame) -> dict[str, str]:
    """Return a mapping of column names to their Pandas data types."""
    return {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()}
