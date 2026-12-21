"""Core classifications used by the public synthetic example."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


PRODUCTS = ("csr", "gsfc", "jpl")
HIGH_STRESS_CLASSES = {"high", "extremely high"}
BOOLEAN_COLUMNS = (
    "lower_storage",
    "high_water_stress",
    "both_conditions",
    "lower_storage_without_high_stress",
)


def _required_columns(products: Iterable[str] = PRODUCTS) -> set[str]:
    columns = {
        "facility_id",
        "campus_id",
        "country",
        "region",
        "annual_stress_class",
    }
    for product in products:
        columns.add(f"{product}_difference_cm")
        columns.add(f"{product}_pvalue")
    return columns


def validate_facilities(frame: pd.DataFrame) -> None:
    """Validate the minimum schema needed for the public classification."""
    missing = sorted(_required_columns() - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The facility table is empty.")
    if frame["facility_id"].isna().any():
        raise ValueError("facility_id contains missing values.")
    if frame["facility_id"].duplicated().any():
        duplicated = frame.loc[frame["facility_id"].duplicated(), "facility_id"].tolist()
        raise ValueError(f"facility_id must be unique; duplicates: {duplicated}")


def classify_facilities(frame: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Classify lower storage, high stress and their intersection.

    Lower recent storage requires a negative recent-minus-reference difference
    with a two-sided P value below ``alpha`` in at least two of three products.
    High water stress includes the high and extremely high annual classes.
    """
    validate_facilities(frame)
    result = frame.copy()

    agreement_columns: list[str] = []
    for product in PRODUCTS:
        difference = pd.to_numeric(result[f"{product}_difference_cm"], errors="coerce")
        pvalue = pd.to_numeric(result[f"{product}_pvalue"], errors="coerce")
        column = f"{product}_significant_reduction"
        result[column] = difference.lt(0) & pvalue.lt(alpha)
        agreement_columns.append(column)

    result["storage_product_agreement"] = result[agreement_columns].sum(axis=1).astype(int)
    result["lower_storage"] = result["storage_product_agreement"].ge(2)

    normalized_stress = (
        result["annual_stress_class"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("–", "-", regex=False)
    )
    result["high_water_stress"] = normalized_stress.isin(HIGH_STRESS_CLASSES)
    result["both_conditions"] = result["lower_storage"] & result["high_water_stress"]
    result["lower_storage_without_high_stress"] = (
        result["lower_storage"] & ~result["high_water_stress"]
    )
    return result


def summarize_facilities(classified: pd.DataFrame) -> pd.DataFrame:
    """Return counts and shares for the four principal facility classifications."""
    missing = [column for column in BOOLEAN_COLUMNS if column not in classified]
    if missing:
        raise ValueError("Run classify_facilities before summarizing the data.")

    labels = {
        "lower_storage": "Lower recent storage",
        "high_water_stress": "High annual water stress",
        "both_conditions": "Both conditions",
        "lower_storage_without_high_stress": "Lower storage without high stress",
    }
    assessed = len(classified)
    records = []
    for column, label in labels.items():
        count = int(classified[column].sum())
        records.append(
            {
                "condition": label,
                "facilities": count,
                "assessed_facilities": assessed,
                "share_percent": 100 * count / assessed,
            }
        )
    return pd.DataFrame.from_records(records)


def summarize_regions(classified: pd.DataFrame) -> pd.DataFrame:
    """Summarize the primary classifications within each region."""
    required = {"region", *BOOLEAN_COLUMNS}
    missing = sorted(required - set(classified.columns))
    if missing:
        raise ValueError(f"Missing columns for regional summary: {', '.join(missing)}")

    grouped = classified.groupby("region", dropna=False)
    summary = grouped[list(BOOLEAN_COLUMNS)].sum().astype(int)
    summary.insert(0, "assessed_facilities", grouped.size())
    for column in BOOLEAN_COLUMNS:
        summary[f"{column}_percent"] = 100 * summary[column] / summary["assessed_facilities"]
    return summary.reset_index().sort_values("region").reset_index(drop=True)


def summarize_campuses(classified: pd.DataFrame) -> pd.DataFrame:
    """Count a campus when at least one assessed facility meets a condition."""
    required = {"campus_id", *BOOLEAN_COLUMNS}
    missing = sorted(required - set(classified.columns))
    if missing:
        raise ValueError(f"Missing columns for campus summary: {', '.join(missing)}")
    if classified["campus_id"].isna().any():
        raise ValueError("campus_id contains missing values.")

    campus = classified.groupby("campus_id", as_index=False)[list(BOOLEAN_COLUMNS)].any()
    assessed = len(campus)
    records = []
    for column in BOOLEAN_COLUMNS:
        count = int(campus[column].sum())
        records.append(
            {
                "condition": column,
                "campuses": count,
                "assessed_campuses": assessed,
                "share_percent": 100 * count / assessed,
            }
        )
    return pd.DataFrame.from_records(records)
