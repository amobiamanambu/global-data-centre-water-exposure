#!/usr/bin/env python3
"""Build the plain shared Excel workbook from the validated CSV tables."""

import os
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Border, Font, Side
from openpyxl.utils import get_column_letter


PROJECT_ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
SHARED_DIR = PROJECT_ROOT / "release"
WORK_DIR = SHARED_DIR / ".work"
OUTPUT = SHARED_DIR / "Core_Analytical_Dataset.xlsx"


def clean_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def add_sheet(workbook, name: str, source: Path, widths: dict[int, float]) -> None:
    data = pd.read_csv(source, low_memory=False)
    worksheet = workbook.create_sheet(name)
    worksheet.freeze_panes = "A2"
    worksheet.sheet_view.showGridLines = True

    bottom = Side(style="thin", color="000000")
    header = []
    for value in data.columns:
        cell = WriteOnlyCell(worksheet, value=value)
        cell.font = Font(name="Arial", size=10, bold=True, color="000000")
        cell.border = Border(bottom=bottom)
        header.append(cell)
    worksheet.append(header)

    for row in data.itertuples(index=False, name=None):
        cells = []
        for value in row:
            cell = WriteOnlyCell(worksheet, value=clean_value(value))
            cell.font = Font(name="Arial", size=10, color="000000")
            cells.append(cell)
        worksheet.append(cells)

    for index in range(1, len(data.columns) + 1):
        worksheet.column_dimensions[get_column_letter(index)].width = widths.get(index, 16)
    worksheet.auto_filter.ref = f"A1:{get_column_letter(len(data.columns))}{len(data) + 1}"


def main() -> None:
    workbook = Workbook(write_only=True)
    add_sheet(
        workbook,
        "Facilities",
        WORK_DIR / "Facilities.csv",
        {1: 20, 2: 28, 3: 28, 4: 28, 5: 18, 6: 10, 7: 14, 8: 18, 9: 18,
         10: 14, 11: 14, 12: 18, 19: 12, 20: 34, 21: 18},
    )
    add_sheet(
        workbook,
        "Population summary",
        WORK_DIR / "Population_summary.csv",
        {1: 62, 2: 22, 3: 14, 4: 14, 5: 20, 6: 24},
    )
    add_sheet(
        workbook,
        "Population by area",
        WORK_DIR / "Population_by_area.csv",
        {1: 30, 2: 30, 3: 14, 4: 24, 5: 20, 6: 16},
    )
    workbook.save(OUTPUT)

    check = load_workbook(OUTPUT, read_only=True, data_only=False)
    expected = {
        "Facilities": (11_439, 107),
        "Population summary": (24, 6),
        "Population by area": (413, 6),
    }
    observed = {}
    for sheet in check.worksheets:
        row_count = 0
        column_count = 0
        for row in sheet.iter_rows():
            row_count += 1
            column_count = max(column_count, len(row))
        observed[sheet.title] = (row_count, column_count)
    if observed != expected:
        raise ValueError(f"Workbook dimensions do not match the validated tables: {observed}")
    print(OUTPUT)
    print(observed)


if __name__ == "__main__":
    main()
