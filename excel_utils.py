from __future__ import annotations

import io
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from extractor import (
    EXTRACTED_REQUIRED_FIELDS,
    parse_uncertain_fields,
    standardize_date_ddmmyyyy,
)

HIGHLIGHT_FIELDS = set(EXTRACTED_REQUIRED_FIELDS)
UNCERTAIN_CELL_FILL = PatternFill(start_color="FFE066", end_color="FFE066", fill_type="solid")
REVIEW_ROW_SOFT_FILL = PatternFill(start_color="FFF9E6", end_color="FFF9E6", fill_type="solid")

# Exact 18 columns (A..R) matching the CE-October MPCC ("October - 2026 Database") sheet
MPCC_SHEET_COLUMNS: list[tuple[str, str]] = [
    ("Id", "id"),
    ("Start time", "start_time"),
    ("Completion time", "completion_time"),
    ("Email", "email"),
    ("Name", "staff_name"),
    ("اسم المركز Center Name", "center_name"),
    ("باللغة العربية اسم المستفيد ثلاثي", "full_name_ar"),
    ("Full name in English (First three names)", "full_name"),
    ("رقم ملف المفوضية", "file_number"),
    ("الرقم الشخصي للمفوضية", "individual_number"),
    ("Passport Number رقم جواز السفر/ الرقم الوطني", "passport_number"),
    ("gender النوع", "gender"),
    ("Birthdate تاريخ الميلاد", "date_of_birth"),
    ("Nationality الجنسية", "nationality"),
    ("Phone number رقم الهاتف", "phone_number"),
    ("Do you have a disability هل لديك أي نوع من أنواع الإعاقة?", "has_disability"),
    (
        "If yes, what is the type of disability? إذا كانت إجابتك على السؤال السابق بنعم، ما هي نوع الإعاقة؟",
        "disability_type",
    ),
    ("محل السكن Residence area", "residence_area"),
]

EXTRA_TRACKING_COLUMNS: list[tuple[str, str]] = [
    ("Issue Date", "issue_date"),
    ("Expiry Date", "expiry_date"),
    ("Needs Review", "needs_review"),
    ("Notes", "notes"),
    ("Source File", "source_file"),
    ("Page Number", "page_number"),
]

DATE_FIELDS = {"completion_time", "date_of_birth", "issue_date", "expiry_date"}


def normalize_header(value: Any) -> str:
    """Normalize an Excel column header (handles NBSP, extra spaces, and case)."""
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


# Maps normalized Excel headers (CE-October MPCC sheet & standard exports) to internal field keys
HEADER_ALIASES: dict[str, str] = {
    # Exact CE-October MPCC ("October - 2026 Database") headers A..R
    "id": "id",
    "start time": "start_time",
    "completion time": "completion_time",
    "email": "email",
    "name": "staff_name",
    "اسم المركز center name": "center_name",
    "center name": "center_name",
    "باللغة العربية اسم المستفيد ثلاثي": "full_name_ar",
    "full name (arabic)": "full_name_ar",
    "full_name_ar": "full_name_ar",
    "full name in english (first three names)": "full_name",
    "full name (english)": "full_name",
    "full name": "full_name",
    "full_name": "full_name",
    "رقم ملف المفوضية": "file_number",
    "file number": "file_number",
    "file_number": "file_number",
    "الرقم الشخصي للمفوضية": "individual_number",
    "unhcr individual number": "individual_number",
    "individual number": "individual_number",
    "individual_number": "individual_number",
    "passport number رقم جواز السفر/ الرقم الوطني": "passport_number",
    "passport number": "passport_number",
    "passport_number": "passport_number",
    "gender النوع": "gender",
    "gender": "gender",
    "birthdate تاريخ الميلاد": "date_of_birth",
    "date of birth": "date_of_birth",
    "date_of_birth": "date_of_birth",
    "birthdate": "date_of_birth",
    "dob": "date_of_birth",
    "nationality الجنسية": "nationality",
    "nationality": "nationality",
    "phone number رقم الهاتف": "phone_number",
    "phone number": "phone_number",
    "phone_number": "phone_number",
    "do you have a disability هل لديك أي نوع من أنواع الإعاقة?": "has_disability",
    "has_disability": "has_disability",
    "if yes, what is the type of disability? إذا كانت إجابتك على السؤال السابق بنعم، ما هي نوع الإعاقة؟": "disability_type",
    "disability_type": "disability_type",
    "محل السكن residence area": "residence_area",
    "residence area": "residence_area",
    "residence_area": "residence_area",
    # Extra optional tracking columns
    "issue date": "issue_date",
    "issue_date": "issue_date",
    "expiry date": "expiry_date",
    "expiry_date": "expiry_date",
    "needs review": "needs_review",
    "needs_review": "needs_review",
    "notes": "notes",
    "source file": "source_file",
    "source_file": "source_file",
    "page number": "page_number",
    "page_number": "page_number",
}


def _clean_cell_value(field_key: str, value: Any) -> Any:
    """Format a value cleanly for Excel output, keeping all dates strictly as DD/MM/YYYY text."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if field_key == "needs_review":
        return bool(value)
    if field_key == "page_number":
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if field_key in DATE_FIELDS:
        formatted = standardize_date_ddmmyyyy(str(value))
        return formatted if formatted else None

    text = str(value).strip()
    return text if text else None


def _auto_fit_columns(ws: openpyxl.worksheet.worksheet.Worksheet) -> None:
    """Set readable column widths based on header and cell contents."""
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            val_len = len(str(val))
            if val_len > max_len:
                max_len = val_len
        ws.column_dimensions[col_letter].width = max(12, min(max_len + 4, 42))


def export_new_excel(
    df: pd.DataFrame,
    include_tracking_columns: bool = False,
) -> bytes:
    """
    Generate a new styled .xlsx workbook matching the exact CE-October MPCC column order (A..R).
    All dates are formatted strictly as DD/MM/YYYY text.
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "October - 2026 Database"

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    columns_spec = list(MPCC_SHEET_COLUMNS)
    if include_tracking_columns:
        columns_spec.extend(EXTRA_TRACKING_COLUMNS)

    # Write header row
    for col_idx, (header_label, _) in enumerate(columns_spec, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header_label)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_alignment
    ws.row_dimensions[1].height = 34

    # Write data rows
    records = df.to_dict(orient="records")
    for row_offset, row_data in enumerate(records, start=2):
        is_review = bool(row_data.get("needs_review", False))
        row_uncertain = parse_uncertain_fields(row_data.get("uncertain_fields"))
        for col_idx, (_, field_key) in enumerate(columns_spec, start=1):
            val = _clean_cell_value(field_key, row_data.get(field_key))
            cell = ws.cell(row=row_offset, column=col_idx, value=val)
            if field_key in DATE_FIELDS and val is not None:
                cell.number_format = "@"
            # Bright yellow highlight on any uncertain (even when filled!) or empty extracted field
            if field_key in HIGHLIGHT_FIELDS and (field_key in row_uncertain or val is None):
                cell.fill = UNCERTAIN_CELL_FILL
            elif is_review:
                cell.fill = REVIEW_ROW_SOFT_FILL

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns_spec))}{max(1, len(records) + 1)}"
    _auto_fit_columns(ws)

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def _load_workbook_from_source(source: str | Path | bytes) -> openpyxl.Workbook:
    if isinstance(source, (bytes, bytearray)):
        return openpyxl.load_workbook(io.BytesIO(source))
    return openpyxl.load_workbook(Path(source))


def inspect_workbook(source: str | Path | bytes) -> tuple[list[str], str]:
    """Return all sheet names and the active sheet name of an existing workbook."""
    wb = _load_workbook_from_source(source)
    try:
        return list(wb.sheetnames), wb.active.title
    finally:
        wb.close()


def _cell_has_meaningful_value(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return val.replace("\u00a0", "").strip() != ""
    return True


def find_next_empty_row(ws: openpyxl.worksheet.worksheet.Worksheet) -> int:
    """Find the first empty row after the last row containing real (non-whitespace/NBSP) data."""
    last_populated = 1
    max_row = ws.max_row
    max_col = ws.max_column

    for row_idx in range(2, max_row + 1):
        row_has_data = False
        for col_idx in range(1, max_col + 1):
            if _cell_has_meaningful_value(ws.cell(row=row_idx, column=col_idx).value):
                row_has_data = True
                break
        if row_has_data:
            last_populated = row_idx

    return last_populated + 1


def _map_sheet_headers(ws: openpyxl.worksheet.worksheet.Worksheet) -> dict[int, tuple[str, str]]:
    """Map 1-based column indices in row 1 to (original_header, internal_field_key)."""
    mapping: dict[int, tuple[str, str]] = {}
    for col_idx in range(1, ws.max_column + 1):
        raw_header = ws.cell(row=1, column=col_idx).value
        norm = normalize_header(raw_header)
        if not norm:
            continue
        field_key = HEADER_ALIASES.get(norm)
        if field_key:
            mapping[col_idx] = (str(raw_header).replace("\u00a0", " ").strip(), field_key)
    return mapping


def preview_append_mapping(
    source: str | Path | bytes,
    sheet_name: str | None = None,
) -> dict[str, Any]:
    """Inspect an existing workbook to preview matched columns and insertion row."""
    wb = _load_workbook_from_source(source)
    try:
        ws = wb[sheet_name] if sheet_name and sheet_name in wb.sheetnames else wb.active
        header_map = _map_sheet_headers(ws)
        next_row = find_next_empty_row(ws)

        matched_labels = [hdr for hdr, _ in header_map.values()]
        is_mpcc = any("المفوضية" in hdr or "المستفيد" in hdr for hdr in matched_labels)
        detected_format = (
            "CE-October MPCC Database"
            if is_mpcc
            else ("Standard / Custom Excel" if header_map else "Unrecognized Headers")
        )

        return {
            "sheet_name": ws.title,
            "next_row": next_row,
            "matched_fields": matched_labels,
            "detected_format": detected_format,
            "total_matched": len(header_map),
        }
    finally:
        wb.close()


def append_to_existing_excel(
    source: str | Path | bytes,
    df: pd.DataFrame,
    sheet_name: str | None = None,
    save_in_place: bool = False,
    create_backup: bool = True,
) -> dict[str, Any]:
    """
    Append verified rows to an existing .xlsx workbook without overwriting existing rows,
    formatting, formulas, or data validations.
    Columns intentionally left blank (Id, Start time, Email, Name, Passport Number, Phone,
    Disability) remain empty; all dates are written strictly as DD/MM/YYYY.
    """
    backup_path: str | None = None

    if save_in_place:
        if isinstance(source, (bytes, bytearray)):
            raise ValueError("Cannot save in place when source is raw bytes.")
        target_path = Path(source)
        if not target_path.exists():
            raise FileNotFoundError(f"Excel file not found: {target_path}")
        if create_backup:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = target_path.with_name(f"{target_path.stem}_backup_{timestamp}{target_path.suffix}")
            shutil.copy2(target_path, backup)
            backup_path = str(backup)

    wb = _load_workbook_from_source(source)
    try:
        ws = wb[sheet_name] if sheet_name and sheet_name in wb.sheetnames else wb.active
        header_map = _map_sheet_headers(ws)
        if not header_map:
            raise ValueError(
                f"No matching column headers found in row 1 of sheet '{ws.title}'. "
                "Ensure the first row contains CE-October MPCC or standard headers."
            )

        start_row = find_next_empty_row(ws)
        records = df.to_dict(orient="records")

        for idx_offset, row_data in enumerate(records):
            target_row = start_row + idx_offset
            row_uncertain = parse_uncertain_fields(row_data.get("uncertain_fields"))
            for col_idx, (_, field_key) in header_map.items():
                val = _clean_cell_value(field_key, row_data.get(field_key))
                cell = ws.cell(row=target_row, column=col_idx)
                cell.value = val
                if field_key in DATE_FIELDS and val is not None:
                    cell.number_format = "@"
                # Highlight uncertain (filled or empty) extracted cells in bright yellow; leave intentionally empty columns untouched
                if field_key in HIGHLIGHT_FIELDS and (field_key in row_uncertain or val is None):
                    cell.fill = UNCERTAIN_CELL_FILL

        out_buf = io.BytesIO()
        wb.save(out_buf)
        updated_bytes = out_buf.getvalue()

        if save_in_place:
            Path(source).write_bytes(updated_bytes)

        return {
            "bytes": updated_bytes,
            "rows_added": len(records),
            "start_row": start_row,
            "sheet_name": ws.title,
            "matched_columns": [hdr for hdr, _ in header_map.values()],
            "backup_path": backup_path,
        }
    finally:
        wb.close()
