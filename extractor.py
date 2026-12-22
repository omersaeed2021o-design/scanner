from __future__ import annotations

import io
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pypdfium2 as pdfium
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-4-hydrogen"
AVAILABLE_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-helium",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-helium",
    "gemini-4-carbon",
    "gemini-4-neon",
]
FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-helium",
    "gemini-3.5-flash",
]

REQUEST_TIMEOUT_MS = 90_000  # 90 seconds per API request so a single page never hangs forever

ARABIC_DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# The 8 core ID fields extracted from the card (highlighted in yellow if uncertain or empty)
EXTRACTED_REQUIRED_FIELDS = [
    "full_name_ar",
    "full_name",
    "file_number",
    "individual_number",
    "gender",
    "date_of_birth",
    "nationality",
    "residence_area",
]

FIELD_SHORT_LABELS: dict[str, str] = {
    "full_name_ar": "Arabic Name",
    "full_name": "English Name",
    "file_number": "رقم الملف (File No.)",
    "individual_number": "الرقم الشخصي (Individual No.)",
    "gender": "Gender",
    "date_of_birth": "Birthdate",
    "nationality": "Nationality",
    "residence_area": "Residence Area",
}

# Columns ordered identically to the CE-October MPCC ("October - 2026 Database") sheet (A..R),
# followed by verification/tracking metadata columns.
MPCC_ROW_COLUMNS = [
    "id",
    "start_time",
    "completion_time",
    "email",
    "staff_name",
    "center_name",
    "full_name_ar",
    "full_name",
    "file_number",
    "individual_number",
    "passport_number",
    "gender",
    "date_of_birth",
    "nationality",
    "phone_number",
    "has_disability",
    "disability_type",
    "residence_area",
]

RECORD_COLUMNS = MPCC_ROW_COLUMNS + [
    "issue_date",
    "expiry_date",
    "uncertain_fields",
    "needs_review",
    "notes",
    "source_file",
    "page_number",
]

VALID_FILE_NUMBER_RE = re.compile(r"^\d{3}-(?:\d{2}[A-Za-z]\d{3,}|\d{2}-\d{3,})$")
VALID_INDIVIDUAL_NUMBER_RE = re.compile(r"^\d{3}-00\d{4,}$")
VALID_DATE_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")


class IDRecord(BaseModel):
    """Structured fields extracted from a single ID card."""

    file_number: str | None = Field(
        default=None,
        description=(
            "UNHCR file number (رقم الملف) at the top-left of the card. Starts with 555- followed by either "
            "two digits + a letter + digits with NO second dash (e.g., 555-18C11214, 555-07C12345) OR "
            "two digits without a letter followed by a second dash and digits (e.g., 555-22-1234, 555-25-12345). "
            "Always write your best reading; if uncertain, also list 'file_number' in uncertain_fields."
        ),
    )
    individual_number: str | None = Field(
        default=None,
        description=(
            "UNHCR individual number (الرقم الشخصي للمفوضية), located to the right after the cardholder's "
            "English full name (usually in parentheses, starting with 555-00, e.g., 555-00241226). "
            "Always write your best reading; if uncertain, also list 'individual_number' in uncertain_fields."
        ),
    )
    full_name_ar: str | None = Field(
        default=None,
        description="Cardholder's full name in Arabic as written on the ID. Always write your best reading; if uncertain, add 'full_name_ar' to uncertain_fields.",
    )
    full_name: str | None = Field(
        default=None,
        description="Cardholder's full name in English without the individual number in parentheses. Always write your best reading; if uncertain, add 'full_name' to uncertain_fields.",
    )
    gender: str | None = Field(
        default=None,
        description="Cardholder gender identified as 'male' or 'female'. If uncertain, still write best guess and add 'gender' to uncertain_fields.",
    )
    date_of_birth: str | None = Field(
        default=None,
        description="Date of birth standardized strictly to DD/MM/YYYY. Always write your best reading; if uncertain, add 'date_of_birth' to uncertain_fields.",
    )
    nationality: str | None = Field(
        default=None,
        description="Nationality standardized to English (e.g., Eritrean, Sudanese, Syrian). Always write your best reading; if uncertain, add 'nationality' to uncertain_fields.",
    )
    residence_area: str | None = Field(
        default=None,
        description="Residence area taken from the bottom of the card (عنوان الإقامة بمصر). Always write your best reading; if uncertain, add 'residence_area' to uncertain_fields.",
    )
    issue_date: str | None = Field(
        default=None,
        description="Card issue date standardized strictly to DD/MM/YYYY.",
    )
    expiry_date: str | None = Field(
        default=None,
        description="Card expiry date standardized strictly to DD/MM/YYYY.",
    )
    uncertain_fields: list[str] = Field(
        default_factory=list,
        description=(
            "List of field names where the scan was blurry, faded, stamped over, or slightly uncertain "
            "(e.g., ['file_number', 'individual_number']). STILL write your best reading in the field itself "
            "so it can be displayed and highlighted in yellow for quick verification."
        ),
    )
    person_role: Literal["main_cardholder", "principal_applicant_header", "dependent_child"] = Field(
        default="main_cardholder",
        description=(
            "Role on the UNHCR card: 'main_cardholder' for the main person on the RIGHT side (with the photo, "
            "UNHCR logo, issue/expiry dates, and residence address); 'principal_applicant_header' if only from "
            "the top file-holder header; 'dependent_child' if from the LEFT-side children/dependents list "
            "(do NOT extract dependents; only extract 'main_cardholder')."
        ),
    )
    needs_review: bool = Field(
        default=False,
        description="Set to true if ANY field is blurry, cut off, obscured, empty, or uncertain.",
    )
    notes: str | None = Field(
        default=None,
        description="Brief explanation when needs_review is true; otherwise null.",
    )


class PageExtractionResult(BaseModel):
    """List of all ID records found on a single PDF page."""

    records: list[IDRecord] = Field(
        default_factory=list,
        description="All ID cards extracted from this page (empty if no ID card is present).",
    )


def parse_uncertain_fields(value: Any) -> set[str]:
    """Parse uncertain_fields whether stored as a list or comma-separated string."""
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(x).strip() for x in value if str(x).strip()}
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return set()
    return {part.strip() for part in text.split(",") if part.strip()}


def serialize_uncertain_fields(fields: set[str] | list[str]) -> str:
    """Serialize uncertain field names to a clean comma-separated string."""
    ordered = [f for f in EXTRACTED_REQUIRED_FIELDS if f in fields]
    extras = sorted(f for f in fields if f not in EXTRACTED_REQUIRED_FIELDS)
    return ",".join(ordered + extras)


def normalize_digits(value: str | None) -> str | None:
    """Convert Arabic-Indic and Eastern Arabic numerals to Western digits."""
    if value is None:
        return None
    cleaned = value.translate(ARABIC_DIGIT_TRANSLATION).strip()
    return cleaned if cleaned else None


def normalize_file_number(value: str | None) -> str | None:
    """Normalize UNHCR file number spacing/dashes for both 555-18C11214 and 555-22-1234 patterns."""
    cleaned = normalize_digits(value)
    if not cleaned:
        return None
    cleaned = cleaned.replace("—", "-").replace("–", "-")
    m_letter = re.fullmatch(r"(\d{3})\s*-\s*(\d{2}[A-Za-z])[\s-]*(\d+)", cleaned)
    if m_letter:
        return f"{m_letter.group(1)}-{m_letter.group(2).upper()}{m_letter.group(3)}"
    m_digits = re.fullmatch(r"(\d{3})\s*-\s*(\d{2})\s*[- ]\s*(\d+)", cleaned)
    if m_digits:
        return f"{m_digits.group(1)}-{m_digits.group(2)}-{m_digits.group(3)}"
    return cleaned


def standardize_date_ddmmyyyy(value: str | None) -> str | None:
    """Normalize common numeric date variants to DD/MM/YYYY."""
    cleaned = normalize_digits(value)
    if not cleaned:
        return None

    m_dmy = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", cleaned)
    if m_dmy:
        day, month, year = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}/{month:02d}/{year:04d}"

    m_ymd = re.fullmatch(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", cleaned)
    if m_ymd:
        year, month, day = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}/{month:02d}/{year:04d}"

    return cleaned


def _looks_uncertain_text(val: str | None) -> bool:
    """Detect explicit uncertainty markers like '?' or 'unclear'."""
    if not val:
        return False
    low = val.strip().lower()
    return "?" in low or "unclear" in low or "unknown" in low or "illegible" in low


def _postprocess_record(record: IDRecord) -> IDRecord:
    """
    Apply deterministic numeral, file/individual swap, gender, and date normalization.
    IMPORTANT: Never erase uncertain values — KEEP the extracted reading in the cell,
    and record the field in `uncertain_fields` so it is highlighted in yellow in both UI and Excel.
    """
    note_parts: list[str] = []
    if isinstance(record.notes, str) and record.notes.strip():
        note_parts.append(record.notes.strip())

    uncertain_set = {
        f.strip()
        for f in (record.uncertain_fields or [])
        if isinstance(f, str) and f.strip() in EXTRACTED_REQUIRED_FIELDS
    }

    gender_raw = record.gender.strip() if isinstance(record.gender, str) and record.gender.strip() else None
    gender: str | None = None
    if gender_raw:
        g_low = gender_raw.lower()
        if g_low in {"m", "male", "ذكر"}:
            gender = "male"
        elif g_low in {"f", "female", "أنثى", "انثى"}:
            gender = "female"
        else:
            gender = gender_raw
            uncertain_set.add("gender")
            note_parts.append(f"Check gender ('{gender_raw}')")

    file_number = normalize_file_number(record.file_number)
    individual_number = normalize_digits(record.individual_number)
    if individual_number:
        individual_number = individual_number.strip("() ").replace("—", "-").replace("–", "-")

    # Safety net: if UNHCR file number and individual number (555-00...) were swapped
    if file_number and individual_number:
        if VALID_INDIVIDUAL_NUMBER_RE.fullmatch(file_number) and VALID_FILE_NUMBER_RE.fullmatch(individual_number):
            file_number, individual_number = normalize_file_number(individual_number), file_number

    values: dict[str, str | None] = {
        "file_number": file_number,
        "individual_number": individual_number,
        "full_name_ar": record.full_name_ar.strip() if record.full_name_ar and record.full_name_ar.strip() else None,
        "full_name": record.full_name.strip() if record.full_name and record.full_name.strip() else None,
        "gender": gender,
        "date_of_birth": standardize_date_ddmmyyyy(record.date_of_birth),
        "nationality": record.nationality.strip() if record.nationality and record.nationality.strip() else None,
        "residence_area": normalize_digits(record.residence_area),
        "issue_date": standardize_date_ddmmyyyy(record.issue_date),
        "expiry_date": standardize_date_ddmmyyyy(record.expiry_date),
    }

    # Flag (WITHOUT clearing!) any field containing uncertainty markers like '?'
    for field_name in EXTRACTED_REQUIRED_FIELDS:
        if _looks_uncertain_text(values[field_name]):
            uncertain_set.add(field_name)
            note_parts.append(f"Verify {FIELD_SHORT_LABELS.get(field_name, field_name)}")

    # Format checks: KEEP the value written, just flag & highlight it in yellow if unusual
    if values["file_number"] and not VALID_FILE_NUMBER_RE.fullmatch(values["file_number"]):
        uncertain_set.add("file_number")
        note_parts.append(f"Verify رقم الملف format ('{values['file_number']}')")

    if values["individual_number"] and not VALID_INDIVIDUAL_NUMBER_RE.fullmatch(values["individual_number"]):
        uncertain_set.add("individual_number")
        note_parts.append(f"Verify الرقم الشخصي format ('{values['individual_number']}')")

    if values["date_of_birth"] and not VALID_DATE_RE.fullmatch(values["date_of_birth"]):
        uncertain_set.add("date_of_birth")
        note_parts.append(f"Verify Birthdate format ('{values['date_of_birth']}')")

    # Flag genuinely missing required fields as well so they are highlighted
    for field_name in EXTRACTED_REQUIRED_FIELDS:
        if not values[field_name]:
            uncertain_set.add(field_name)

    needs_review = bool(record.needs_review) or len(uncertain_set) > 0
    if needs_review and not note_parts and uncertain_set:
        labels = [FIELD_SHORT_LABELS.get(f, f) for f in EXTRACTED_REQUIRED_FIELDS if f in uncertain_set]
        if labels:
            note_parts.append("Verify highlighted: " + ", ".join(labels))

    deduped_notes = list(dict.fromkeys(note_parts))
    final_notes = "; ".join(deduped_notes) if deduped_notes else None

    return IDRecord(
        file_number=values["file_number"],
        individual_number=values["individual_number"],
        full_name_ar=values["full_name_ar"],
        full_name=values["full_name"],
        gender=values["gender"],
        date_of_birth=values["date_of_birth"],
        nationality=values["nationality"],
        residence_area=values["residence_area"],
        issue_date=values["issue_date"],
        expiry_date=values["expiry_date"],
        uncertain_fields=sorted(uncertain_set),
        person_role=record.person_role,
        needs_review=needs_review,
        notes=final_notes,
    )


def load_rules(rules_path: Path) -> str:
    """Load extraction rules from disk."""
    if not rules_path.exists():
        return ""
    return rules_path.read_text(encoding="utf-8")


def save_rules(rules_path: Path, rules_text: str) -> None:
    """Persist extraction rules back to disk."""
    rules_path.write_text(rules_text, encoding="utf-8")


def render_pdf_pages(pdf_bytes: bytes, dpi: int = 200) -> list[Image.Image]:
    """Render all pages of a PDF byte buffer into PIL RGB images using pypdfium2."""
    scale = dpi / 72.0
    images: list[Image.Image] = []
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            try:
                bitmap = page.render(scale=scale)
                try:
                    pil_image = bitmap.to_pil().convert("RGB")
                    images.append(pil_image)
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        pdf.close()
    return images


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image as PNG bytes for Streamlit display and caching."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _count_cardholder_details(rec: IDRecord) -> int:
    """Count personal detail fields that belong to the bottom cardholder section (بيانات صاحب البطاقة)."""
    return sum(
        1
        for v in (rec.date_of_birth, rec.nationality, rec.residence_area, rec.gender)
        if v is not None and str(v).strip() != ""
    )


def _count_filled_extracted(rec: IDRecord) -> int:
    """Count how many of the 8 core extracted fields are populated."""
    return sum(
        1
        for field_name in EXTRACTED_REQUIRED_FIELDS
        if getattr(rec, field_name) is not None and str(getattr(rec, field_name)).strip() != ""
    )


def _merge_top_into_bottom(top_rec: IDRecord, bottom_rec: IDRecord) -> IDRecord:
    """
    Keep ONLY the bottom cardholder record, inheriting file_number (and issue/expiry date if missing)
    from the mistakenly split top Principal Applicant record.
    """
    merged_file_number = bottom_rec.file_number or top_rec.file_number
    merged_issue = bottom_rec.issue_date or top_rec.issue_date
    merged_expiry = bottom_rec.expiry_date or top_rec.expiry_date

    kept_uncertain = [
        f for f in bottom_rec.uncertain_fields
        if f != "file_number" or not merged_file_number
    ]
    if not bottom_rec.file_number and top_rec.file_number and "file_number" in top_rec.uncertain_fields:
        kept_uncertain.append("file_number")

    merged = IDRecord(
        file_number=merged_file_number,
        individual_number=bottom_rec.individual_number,
        full_name_ar=bottom_rec.full_name_ar,
        full_name=bottom_rec.full_name,
        gender=bottom_rec.gender,
        date_of_birth=bottom_rec.date_of_birth,
        nationality=bottom_rec.nationality,
        residence_area=bottom_rec.residence_area,
        issue_date=merged_issue,
        expiry_date=merged_expiry,
        uncertain_fields=kept_uncertain,
        needs_review=False,
        notes=None,
    )
    return _postprocess_record(merged)


def deduplicate_page_records(
    records: list[IDRecord],
    single_id_per_page: bool = False,
) -> list[IDRecord]:
    """
    Clean up page-level extraction artifacts:
    1. Drop completely empty phantom rows (all 8 core extracted fields are None).
    2. Drop any record classified as 'dependent_child' (left-side children/dependents list).
    3. Merge & remove Principal-Applicant-at-top splits so ONLY the Cardholder below is kept
       (preserving the top file_number on the cardholder record).
    4. Remove exact duplicates (same individual_number on the same page).
    5. If single_id_per_page is enabled and >1 records remain, keep the main cardholder record.
    """
    non_empty = [
        r for r in records
        if _count_filled_extracted(r) > 0 and r.person_role != "dependent_child"
    ]
    if len(non_empty) <= 1:
        return non_empty

    merged_list: list[IDRecord] = []
    i = 0
    while i < len(non_empty):
        if i + 1 < len(non_empty):
            r_top = non_empty[i]
            r_bot = non_empty[i + 1]

            same_file = bool(r_top.file_number and r_bot.file_number and r_top.file_number == r_bot.file_number)
            top_has_file_bot_missing = bool(r_top.file_number and not r_bot.file_number)

            top_details = _count_cardholder_details(r_top)
            bot_details = _count_cardholder_details(r_bot)

            is_role_pa_split = (
                r_top.person_role == "principal_applicant_header"
                and r_bot.person_role == "main_cardholder"
            )
            is_pa_header_split = (same_file or top_has_file_bot_missing) and top_details <= 1 and bot_details >= 2
            is_duplicated_card_split = (
                same_file
                and r_top.date_of_birth is not None
                and r_top.date_of_birth == r_bot.date_of_birth
                and r_top.nationality == r_bot.nationality
                and r_top.residence_area == r_bot.residence_area
            )
            is_exact_same_person = bool(
                r_top.individual_number
                and r_bot.individual_number
                and r_top.individual_number == r_bot.individual_number
            )

            if is_role_pa_split or is_pa_header_split or is_duplicated_card_split or is_exact_same_person:
                merged_list.append(_merge_top_into_bottom(r_top, r_bot))
                i += 2
                continue

        merged_list.append(non_empty[i])
        i += 1

    if single_id_per_page and len(merged_list) > 1:
        chosen = max(
            merged_list,
            key=lambda r: (
                1 if r.person_role == "main_cardholder" else 0,
                _count_filled_extracted(r),
                _count_cardholder_details(r),
            ),
        )
        for other in merged_list:
            if other is not chosen and not chosen.file_number and other.file_number:
                chosen = _merge_top_into_bottom(other, chosen)
        return [chosen]

    return merged_list


def _prepare_gemini_image_part(image: Image.Image, jpeg_quality: int = 95) -> types.Part:
    """Encode full-resolution PIL image as high-quality JPEG bytes (no downscaling to preserve tiny Arabic/digit detail)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def create_genai_client(api_key: str, timeout_ms: int = REQUEST_TIMEOUT_MS) -> genai.Client:
    """Create a Gemini client with a strict per-request timeout."""
    return genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def extract_ids_from_image(
    image: Image.Image,
    rules_text: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    single_id_per_page: bool = False,
    client: genai.Client | None = None,
    fast_mode: bool = False,
) -> list[IDRecord]:
    """Send a rendered page image and extraction rules to Gemini and return structured ID records."""
    if not api_key or not api_key.strip():
        raise ValueError("Missing GEMINI_API_KEY. Set it in .env or enter it in the sidebar.")

    if client is None:
        client = create_genai_client(api_key)
    image_part = _prepare_gemini_image_part(image)

    cardinality_rule = (
        "CARDINALITY RULE: This page contains AT MOST ONE ID card. Return AT MOST ONE item in `records` "
        "(or an empty list if blank). NEVER return two items for one card.\n"
        if single_id_per_page
        else (
            "ANTI-DUPLICATE RULE: A single UNHCR card shows BOTH a Principal Applicant at the top AND "
            "a Cardholder below (`بيانات صاحب البطاقة`). These are ONE card — NEVER return two records for one card! "
            "Combine the top-left `file_number` (`رقم الملف`) with ONLY the Cardholder details from BELOW (`بيانات صاحب البطاقة`).\n"
        )
    )
    prompt = (
        "Follow the extraction rules carefully to extract ID card records from the attached scanned page image.\n"
        f"{cardinality_rule}"
        "MAIN PERSON WITH PHOTO ONLY (STRICTLY IGNORE DEPENDENTS/CHILDREN): A folded UNHCR card has two halves. "
        "Extract ONLY the single main person on the half that has the UNHCR blue logo, barcode, cardholder's PHOTO, "
        "`تاريخ إصدار البطاقة`, `تاريخ الانتهاء`, and `عنوان الإقامة بمصر` (the RIGHT side when upright). "
        "COMPLETELY IGNORE the opposite half (LEFT side when upright) that lists children / dependents "
        "(`أفراد الأسرة` / `المعالين` / `الأطفال` / Dependents table) — NEVER extract any child or dependent.\n"
        "FIELD-BY-FIELD RULE (CRITICAL): Evaluate every field independently (`file_number`, `individual_number`, "
        "`full_name_ar`, `full_name`, `gender`, `date_of_birth`, `nationality`, `residence_area`). "
        "NEVER leave the full row blank because one or two fields are unclear! If e.g. `date_of_birth` is blurry "
        "or unreadable, STILL extract and fill every other clear field (`file_number`, `individual_number`, names, "
        "`gender`, `nationality`, `residence_area`). For any unclear field, write your best reading (or `null` only "
        "if completely unreadable), add that specific field name to `uncertain_fields` (so it gets highlighted in yellow), "
        "and set `needs_review = true`.\n\n"
        "=== EXTRACTION RULES ===\n"
        f"{rules_text.strip()}\n"
        "=== END OF RULES ===\n\n"
        "Return valid JSON matching the required schema."
    )

    models_to_try = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]
    response = None
    last_error: Exception | None = None

    def _parse_retry_delay_seconds(err_text: str) -> float | None:
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
        m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", err_text)
        if m2:
            return float(m2.group(1))
        return None

    # Pass 1: try each model quickly; if all hit 429 rate limits, wait for Google's retryDelay and retry cleanly
    for round_idx in range(2):
        shortest_retry_wait: float | None = None
        for candidate_model in models_to_try:
            use_thinking_budget_zero = fast_mode
            for attempt in range(2):
                try:
                    config_kwargs: dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": PageExtractionResult,
                        "temperature": 0.0,
                    }
                    if use_thinking_budget_zero:
                        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=[prompt, image_part],
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    err_str = str(exc)
                    if use_thinking_budget_zero and ("thinking" in err_str.lower() or "400" in err_str):
                        use_thinking_budget_zero = False
                        continue
                    is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                    is_503 = "503" in err_str or "UNAVAILABLE" in err_str
                    if is_429:
                        delay = _parse_retry_delay_seconds(err_str)
                        if delay is not None:
                            shortest_retry_wait = delay if shortest_retry_wait is None else min(shortest_retry_wait, delay)
                        break  # Immediately try next fallback model before sleeping
                    if is_503 and attempt == 0:
                        time.sleep(1.5)
                        continue
                    if is_503 or "404" in err_str or "NOT_FOUND" in err_str:
                        break
                    raise
            if response is not None:
                break

        if response is not None:
            break

        # If every model hit 429 on round 0, sleep for Google's requested retryDelay (+2s buffer) and try round 1
        if round_idx == 0 and shortest_retry_wait is not None:
            time.sleep(min(shortest_retry_wait + 2.0, 65.0))
            continue
        break

    if response is None:
        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

    parsed: PageExtractionResult | None = None
    if getattr(response, "parsed", None) is not None:
        raw_parsed = response.parsed
        if isinstance(raw_parsed, PageExtractionResult):
            parsed = raw_parsed
        elif isinstance(raw_parsed, dict):
            parsed = PageExtractionResult.model_validate(raw_parsed)

    if parsed is None:
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        parsed = PageExtractionResult.model_validate_json(text)

    processed = [_postprocess_record(rec) for rec in parsed.records]
    return deduplicate_page_records(processed, single_id_per_page=single_id_per_page)


def records_to_rows(
    records: list[IDRecord],
    source_file: str,
    page_number: int,
    entry_date: str | None = None,
    center_name: str = "October MPCC",
) -> list[dict[str, Any]]:
    """Convert extracted IDRecord models into flat dicts matching the CE-October MPCC structure (A..R)."""
    today_str = standardize_date_ddmmyyyy(entry_date) or datetime.now().strftime("%d/%m/%Y")
    rows: list[dict[str, Any]] = []
    for rec in records:
        row: dict[str, Any] = {
            "id": None,
            "start_time": None,
            "completion_time": today_str,
            "email": None,
            "staff_name": None,
            "center_name": center_name,
            "full_name_ar": rec.full_name_ar,
            "full_name": rec.full_name,
            "file_number": rec.file_number,
            "individual_number": rec.individual_number,
            "passport_number": None,
            "gender": rec.gender,
            "date_of_birth": rec.date_of_birth,
            "nationality": rec.nationality,
            "phone_number": None,
            "has_disability": None,
            "disability_type": None,
            "residence_area": rec.residence_area,
            "issue_date": rec.issue_date,
            "expiry_date": rec.expiry_date,
            "uncertain_fields": serialize_uncertain_fields(rec.uncertain_fields),
            "needs_review": rec.needs_review,
            "notes": rec.notes,
            "source_file": source_file,
            "page_number": page_number,
        }
        rows.append(row)
    return rows


def make_error_row(
    source_file: str,
    page_number: int,
    error_message: str,
    entry_date: str | None = None,
    center_name: str = "October MPCC",
) -> dict[str, Any]:
    """Create a flagged placeholder row when a page fails extraction."""
    today_str = standardize_date_ddmmyyyy(entry_date) or datetime.now().strftime("%d/%m/%Y")
    row: dict[str, Any] = {col: None for col in RECORD_COLUMNS}
    row["completion_time"] = today_str
    row["center_name"] = center_name
    row["uncertain_fields"] = serialize_uncertain_fields(EXTRACTED_REQUIRED_FIELDS)
    row["needs_review"] = True
    row["notes"] = f"Extraction error: {error_message}"
    row["source_file"] = source_file
    row["page_number"] = page_number
    return row
