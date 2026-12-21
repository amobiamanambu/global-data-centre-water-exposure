from pathlib import Path

import pandas as pd

from datacentre_water.core import (
    classify_facilities,
    summarize_campuses,
    summarize_facilities,
    summarize_regions,
)


SAMPLE = Path("data/sample/synthetic_facilities.csv")


def test_synthetic_classification_counts() -> None:
    classified = classify_facilities(pd.read_csv(SAMPLE))
    assert len(classified) == 24
    assert int(classified["lower_storage"].sum()) == 16
    assert int(classified["high_water_stress"].sum()) == 11
    assert int(classified["both_conditions"].sum()) == 7
    assert int(classified["lower_storage_without_high_stress"].sum()) == 9


def test_summaries_are_complete() -> None:
    classified = classify_facilities(pd.read_csv(SAMPLE))
    facility_summary = summarize_facilities(classified)
    region_summary = summarize_regions(classified)
    campus_summary = summarize_campuses(classified)

    assert len(facility_summary) == 4
    assert set(region_summary["region"]) == {
        "Africa",
        "Asia",
        "Europe",
        "North America",
        "Oceania",
        "South America",
    }
    assert campus_summary["assessed_campuses"].nunique() == 1
    assert int(campus_summary["assessed_campuses"].iloc[0]) == 18


def test_arid_class_is_not_high_stress() -> None:
    frame = pd.read_csv(SAMPLE).iloc[[0]].copy()
    frame["annual_stress_class"] = "Arid and low water use"
    classified = classify_facilities(frame)
    assert not bool(classified["high_water_stress"].iloc[0])
