from __future__ import annotations

import hmac
import io
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from PIL import Image

from excel_utils import (
    append_to_existing_excel,
    export_new_excel,
    inspect_workbook,
    preview_append_mapping,
)
from extractor import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    EXTRACTED_REQUIRED_FIELDS,
    FIELD_SHORT_LABELS,
    RECORD_COLUMNS,
    create_genai_client,
    extract_ids_from_image,
    image_to_png_bytes,
    load_rules,
    make_error_row,
    parse_uncertain_fields,
    records_to_rows,
    render_pdf_pages,
    save_rules,
    serialize_uncertain_fields,
)

BASE_DIR = Path(__file__).resolve().parent
RULES_PATH = BASE_DIR / "rules.txt"
ENV_PATH = BASE_DIR / ".env"
SESSION_CACHE_DIR = BASE_DIR / ".session_cache"
CACHE_RECORDS_PATH = SESSION_CACHE_DIR / "records.json"
CACHE_PAGES_DIR = SESSION_CACHE_DIR / "pages"
CACHE_PAGES_META_PATH = SESSION_CACHE_DIR / "pages_meta.json"
CACHE_ROTATIONS_PATH = SESSION_CACHE_DIR / "rotations.json"

# Load .env from project root if present (override=True picks up edits on refresh)
load_dotenv(dotenv_path=ENV_PATH, override=True)

st.set_page_config(
    page_title="ID PDF to Excel Extractor — CE-October MPCC",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)


def save_cached_records(df: pd.DataFrame) -> None:
    """Persist extracted records to disk so browser refreshes never lose data."""
    SESSION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = ensure_df_schema(df)
    records = clean_df.where(pd.notna(clean_df), None).to_dict(orient="records")
    CACHE_RECORDS_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_cached_records() -> pd.DataFrame:
    """Load persisted records from disk if available."""
    if not CACHE_RECORDS_PATH.exists():
        return pd.DataFrame(columns=RECORD_COLUMNS)
    try:
        raw = json.loads(CACHE_RECORDS_PATH.read_text(encoding="utf-8"))
        if not raw:
            return pd.DataFrame(columns=RECORD_COLUMNS)
        return ensure_df_schema(pd.DataFrame(raw, columns=RECORD_COLUMNS))
    except Exception:
        return pd.DataFrame(columns=RECORD_COLUMNS)


def save_cached_pages(page_images: list[dict[str, Any]]) -> None:
    """Persist rendered page scan images and metadata to disk for verification after refresh."""
    CACHE_PAGES_DIR.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    for idx, entry in enumerate(page_images):
        filename = f"page_{idx:04d}.png"
        page_path = CACHE_PAGES_DIR / filename
        if not page_path.exists() or entry.get("_dirty", False):
            page_path.write_bytes(entry["png_bytes"])
        meta.append(
            {
                "key": entry["key"],
                "source_file": entry["source_file"],
                "page_number": entry["page_number"],
                "filename": filename,
            }
        )
    CACHE_PAGES_META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_cached_pages() -> list[dict[str, Any]]:
    """Load persisted page scan images from disk if available."""
    if not CACHE_PAGES_META_PATH.exists():
        return []
    try:
        meta = json.loads(CACHE_PAGES_META_PATH.read_text(encoding="utf-8"))
        loaded: list[dict[str, Any]] = []
        for item in meta:
            page_path = CACHE_PAGES_DIR / item["filename"]
            if page_path.exists():
                loaded.append(
                    {
                        "key": item["key"],
                        "source_file": item["source_file"],
                        "page_number": item["page_number"],
                        "png_bytes": page_path.read_bytes(),
                    }
                )
        return loaded
    except Exception:
        return []


def save_cached_rotations(rotations: dict[str, int]) -> None:
    SESSION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_ROTATIONS_PATH.write_text(json.dumps(rotations, ensure_ascii=False), encoding="utf-8")


def load_cached_rotations() -> dict[str, int]:
    if not CACHE_ROTATIONS_PATH.exists():
        return {}
    try:
        return dict(json.loads(CACHE_ROTATIONS_PATH.read_text(encoding="utf-8")))
    except Exception:
        return {}


def clear_session_cache() -> None:
    """Remove all persisted extracted data and cached page images from disk."""
    if SESSION_CACHE_DIR.exists():
        shutil.rmtree(SESSION_CACHE_DIR, ignore_errors=True)


def init_session_state() -> None:
    if "rules_text" not in st.session_state:
        st.session_state["rules_text"] = load_rules(RULES_PATH)
    if "records_df" not in st.session_state:
        st.session_state["records_df"] = load_cached_records()
    if "page_images" not in st.session_state:
        st.session_state["page_images"] = load_cached_pages()
    if "page_rotations" not in st.session_state:
        st.session_state["page_rotations"] = load_cached_rotations()
    if "selected_page_idx" not in st.session_state:
        st.session_state["selected_page_idx"] = 0
    if "appended_download" not in st.session_state:
        st.session_state["appended_download"] = None
    if "editor_version" not in st.session_state:
        st.session_state["editor_version"] = 0


def ensure_df_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee all expected columns exist with consistent types."""
    out = df.copy()
    for col in RECORD_COLUMNS:
        if col not in out.columns:
            out[col] = False if col == "needs_review" else None
    out = out[RECORD_COLUMNS]
    out["needs_review"] = out["needs_review"].fillna(False).astype(bool)
    return out


def merge_filtered_edits(
    master_df: pd.DataFrame,
    visible_indices: list[Any],
    edited_view: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge edits (updates, additions, deletions) from a filtered view back into master_df.
    If the user edits an uncertain cell or unchecks needs_review, clears its yellow highlight flag.
    """
    clean_edited = edited_view.drop(columns=["review_status", "uncertain_summary"], errors="ignore").copy()
    clean_edited = ensure_df_schema(clean_edited)

    # Clear uncertain flag on any individual field the user manually edited, or if needs_review was unchecked
    for idx in clean_edited.index:
        if idx in master_df.index:
            old_row = master_df.loc[idx]
            row_uncertain = parse_uncertain_fields(old_row.get("uncertain_fields"))
            was_review = bool(old_row.get("needs_review", False))
            now_review = bool(clean_edited.at[idx, "needs_review"])

            if was_review and not now_review:
                row_uncertain.clear()
            else:
                for field in EXTRACTED_REQUIRED_FIELDS:
                    old_val = "" if _is_empty_val(old_row.get(field)) else str(old_row.get(field)).strip()
                    new_val = "" if _is_empty_val(clean_edited.at[idx, field]) else str(clean_edited.at[idx, field]).strip()
                    if new_val != old_val and new_val != "":
                        row_uncertain.discard(field)
            clean_edited.at[idx, "uncertain_fields"] = serialize_uncertain_fields(row_uncertain)

    hidden_df = master_df.drop(index=visible_indices, errors="ignore").copy()

    used_indices = set(hidden_df.index.tolist())
    next_idx = (max(master_df.index.tolist()) + 1) if len(master_df.index) > 0 else 0
    new_index: list[int] = []
    for idx in clean_edited.index:
        if idx in visible_indices and idx not in used_indices:
            new_index.append(int(idx))
            used_indices.add(int(idx))
        else:
            while next_idx in used_indices:
                next_idx += 1
            new_index.append(next_idx)
            used_indices.add(next_idx)
            next_idx += 1

    clean_edited.index = pd.Index(new_index)
    merged = pd.concat([hidden_df, clean_edited], axis=0).sort_index()
    return ensure_df_schema(merged)


def _is_empty_val(val: Any) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    return str(val).strip() == ""


def get_highlighted_field_keys(row: pd.Series) -> list[str]:
    """Return extracted field keys that are marked uncertain OR empty."""
    uncertain = parse_uncertain_fields(row.get("uncertain_fields"))
    result: list[str] = []
    for field in EXTRACTED_REQUIRED_FIELDS:
        if field in uncertain or _is_empty_val(row.get(field)):
            result.append(field)
    return result


def get_missing_extracted_labels(row: pd.Series) -> list[str]:
    """Return short labels for any extracted ID field marked uncertain or empty."""
    return [FIELD_SHORT_LABELS.get(f, f) for f in get_highlighted_field_keys(row)]


def build_highlighted_preview(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Style the verification preview with bright yellow cells wherever an extracted field is uncertain or empty."""
    preview_cols = [
        "full_name_ar",
        "full_name",
        "file_number",
        "individual_number",
        "gender",
        "date_of_birth",
        "nationality",
        "residence_area",
        "notes",
    ]
    rename_map = {
        "full_name_ar": "الاسم بالعربية",
        "full_name": "English Name",
        "file_number": "رقم ملف المفوضية",
        "individual_number": "الرقم الشخصي للمفوضية",
        "gender": "Gender",
        "date_of_birth": "Birthdate",
        "nationality": "Nationality",
        "residence_area": "Residence Area",
        "notes": "Notes",
    }
    sub = df[preview_cols].copy()
    highlight_mask = pd.DataFrame(False, index=sub.index, columns=sub.columns)

    for idx, row in df.iterrows():
        flagged_keys = set(get_highlighted_field_keys(row))
        for col in EXTRACTED_REQUIRED_FIELDS:
            is_empty = _is_empty_val(row.get(col))
            if col in flagged_keys or is_empty:
                highlight_mask.at[idx, col] = True
                if is_empty:
                    sub.at[idx, col] = "⚠️ EMPTY"

    sub = sub.rename(columns=rename_map)
    highlight_mask = highlight_mask.rename(columns=rename_map)

    def _highlight_cells(_frame: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=_frame.index, columns=_frame.columns)
        for col in _frame.columns:
            styles.loc[highlight_mask[col], col] = (
                "background-color: #FFE066; color: #7A4F01; font-weight: 700;"
            )
        return styles

    return sub.style.apply(_highlight_cells, axis=None)


def get_rotated_image_bytes(png_bytes: bytes, rotation_cw: int) -> bytes:
    """Rotate cached PNG bytes clockwise by 0/90/180/270 degrees."""
    angle = rotation_cw % 360
    if angle == 0:
        return png_bytes
    with Image.open(io.BytesIO(png_bytes)) as img:
        rotated = img.rotate(-angle, expand=True)
        return image_to_png_bytes(rotated)


def get_config_value(key: str) -> str:
    """Read a config value from .env / environment variables, falling back to Streamlit secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        secret_val = st.secrets.get(key, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


def require_password_login() -> None:
    """Gate the app behind a password login when APP_PASSWORD is configured."""
    expected_password = get_config_value("APP_PASSWORD")
    if not expected_password:
        return

    if st.session_state.get("authenticated", False):
        return

    st.title("🪪 ID PDF to Excel Extractor — Sign In")
    st.caption("Protected workspace for CE-October MPCC beneficiary data entry.")

    with st.form("login_form", clear_on_submit=False):
        entered = st.text_input("App Password", type="password", placeholder="Enter password")
        submitted = st.form_submit_button("Sign In", type="primary")
        if submitted:
            if hmac.compare_digest(entered.strip(), expected_password):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password. Please try again.")

    st.stop()


init_session_state()
require_password_login()

# =============================================================================
# SIDEBAR: API Config, Model Settings, Batch Defaults, Editable Rules
# =============================================================================
with st.sidebar:
    st.header("Configuration")

    if get_config_value("APP_PASSWORD") and st.session_state.get("authenticated", False):
        if st.button("Log Out", width="stretch"):
            st.session_state["authenticated"] = False
            st.rerun()
        st.divider()

    env_api_key = get_config_value("GEMINI_API_KEY")
    if env_api_key and env_api_key != "your_key_here":
        st.success("`GEMINI_API_KEY` loaded from `.env`")
        api_key_input = st.text_input(
            "Override API Key (optional)",
            value="",
            type="password",
            help="Leave blank to use GEMINI_API_KEY from your .env file.",
        )
        effective_api_key = api_key_input.strip() or env_api_key
    else:
        st.warning("`GEMINI_API_KEY` not found in `.env`")
        effective_api_key = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            placeholder="AIza... or AQ....",
            help="Add GEMINI_API_KEY in .env or paste it here for this session.",
        ).strip()

    model_name = st.selectbox(
        "Gemini Vision Model",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        help="gemini-4-helium is the default (fast & verified on your API key); automatically falls back to gemini-4-hydrogen / gemini-3.5-flash on temporary high demand or quota limits.",
    )

    render_dpi = st.select_slider(
        "PDF Render DPI",
        options=[150, 200, 250, 300],
        value=200,
        help="200 DPI is recommended for crisp OCR without oversized images.",
    )

    single_id_per_page = st.checkbox(
        "1 ID card per page (strict)",
        value=False,
        help="Enable if every page has only 1 ID card (guarantees at most 1 row per page, keeping only the cardholder section below). Leave unchecked for pages with multiple IDs scanned together.",
    )

    max_workers = st.slider(
        "Parallel Pages (Speed)",
        min_value=1,
        max_value=8,
        value=5,
        help="Number of pages sent to Gemini at the same time. 5 is ~5x faster than 1-by-1.",
    )

    fast_mode = st.checkbox(
        "Fast Mode (disable extra thinking)",
        value=False,
        help="Leave unchecked (recommended) for highest OCR accuracy on rotated Arabic/English IDs. Check only for very clean scans when you want extra speed.",
    )

    st.divider()
    st.subheader("Sheet Defaults")
    default_center_name = st.text_input(
        "Center Name (`اسم المركز`)",
        value="October MPCC",
    )
    default_entry_date = st.text_input(
        "Completion Date (`DD/MM/YYYY`)",
        value=datetime.now().strftime("%d/%m/%Y"),
        help="Defaults to today's date in DD/MM/YYYY format.",
    )

    st.divider()

    with st.expander("Editable Extraction Rules (`rules.txt`)", expanded=False):
        st.caption(
            "Sent to Gemini on every extraction run. Edit field locations, date formats, "
            "or special ID card instructions without touching code."
        )
        edited_rules = st.text_area(
            "Extraction Instructions",
            value=st.session_state["rules_text"],
            height=360,
            key="rules_editor_area",
            label_visibility="collapsed",
        )
        st.session_state["rules_text"] = edited_rules

        col_save, col_reload = st.columns(2)
        with col_save:
            if st.button("Save Rules", type="primary", width="stretch"):
                save_rules(RULES_PATH, edited_rules)
                st.toast("Saved changes to rules.txt", icon="✅")
        with col_reload:
            if st.button("Reload File", width="stretch"):
                st.session_state["rules_text"] = load_rules(RULES_PATH)
                st.rerun()

    st.divider()

    if st.button("Clear Extracted Session", width="stretch"):
        st.session_state["records_df"] = pd.DataFrame(columns=RECORD_COLUMNS)
        st.session_state["page_images"] = []
        st.session_state["page_rotations"] = {}
        st.session_state["selected_page_idx"] = 0
        st.session_state["appended_download"] = None
        st.session_state["editor_version"] += 1
        clear_session_cache()
        st.rerun()


# =============================================================================
# MAIN HEADER & SECTION 1: PDF UPLOAD & EXTRACTION
# =============================================================================
st.title("Scanned ID PDF to Excel Extractor")
st.caption(
    "Columns are ordered to match the **CE-October MPCC (`October - 2026 Database`)** sheet (A–R), "
    "with `Completion time` set to today's date (`DD/MM/YYYY`), `Center Name` set to `October MPCC`, "
    "and all dates standardized to `DD/MM/YYYY`."
)

st.subheader("1. Upload & Process Scanned PDFs")

uploaded_pdfs = st.file_uploader(
    "Upload one or more scanned PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

col_run, col_append_mode = st.columns([2, 3])
with col_run:
    run_extraction = st.button(
        "Extract IDs from PDFs",
        type="primary",
        disabled=not uploaded_pdfs,
        width="stretch",
    )
with col_append_mode:
    keep_existing_session = st.checkbox(
        "Keep previously extracted records in this session (append new batch)",
        value=False,
    )

if run_extraction and uploaded_pdfs:
    if not effective_api_key:
        st.error("Please provide a valid `GEMINI_API_KEY` in `.env` or in the sidebar before extracting.")
    else:
        status_placeholder = st.empty()
        progress_bar = st.progress(0.0)

        rendered_jobs: list[dict[str, Any]] = []
        render_errors: list[str] = []

        status_placeholder.info(f"Rendering {len(uploaded_pdfs)} PDF file(s) at {render_dpi} DPI...")
        for pdf_file in uploaded_pdfs:
            try:
                pdf_bytes = pdf_file.getvalue()
                pil_pages = render_pdf_pages(pdf_bytes, dpi=render_dpi)
                for idx, pil_img in enumerate(pil_pages, start=1):
                    page_key = f"{pdf_file.name} — Page {idx}"
                    rendered_jobs.append(
                        {
                            "key": page_key,
                            "source_file": pdf_file.name,
                            "page_number": idx,
                            "pil_image": pil_img,
                            "png_bytes": image_to_png_bytes(pil_img),
                        }
                    )
            except Exception as exc:
                render_errors.append(f"{pdf_file.name}: {exc}")

        if render_errors:
            for err in render_errors:
                st.error(f"Failed to render PDF — {err}")

        total_pages = len(rendered_jobs)
        if total_pages == 0:
            progress_bar.empty()
            status_placeholder.warning("No PDF pages were rendered.")
        else:
            rules_snapshot = st.session_state["rules_text"]
            shared_client = create_genai_client(effective_api_key)
            results_by_idx: dict[int, list[dict[str, Any]]] = {}
            errors_to_show: list[str] = []

            # Preserve existing session records if appending; prepare page entries upfront
            base_df = (
                st.session_state["records_df"].copy()
                if keep_existing_session and not st.session_state["records_df"].empty
                else pd.DataFrame(columns=RECORD_COLUMNS)
            )
            new_page_entries: list[dict[str, Any]] = [
                {
                    "key": job["key"],
                    "source_file": job["source_file"],
                    "page_number": job["page_number"],
                    "png_bytes": job["png_bytes"],
                    "_dirty": True,
                }
                for job in rendered_jobs
            ]
            if keep_existing_session and not st.session_state["records_df"].empty:
                st.session_state["page_images"].extend(new_page_entries)
            else:
                clear_session_cache()
                st.session_state["page_images"] = new_page_entries
                st.session_state["page_rotations"] = {}
                st.session_state["selected_page_idx"] = 0
            save_cached_pages(st.session_state["page_images"])
            for entry in st.session_state["page_images"]:
                entry.pop("_dirty", None)

            def _process_single_job(idx: int, job: dict[str, Any]) -> tuple[int, list[dict[str, Any]], str | None]:
                try:
                    id_records = extract_ids_from_image(
                        image=job["pil_image"],
                        rules_text=rules_snapshot,
                        api_key=effective_api_key,
                        model_name=model_name,
                        single_id_per_page=single_id_per_page,
                        client=shared_client,
                        fast_mode=fast_mode,
                    )
                    rows = records_to_rows(
                        id_records,
                        source_file=job["source_file"],
                        page_number=job["page_number"],
                        entry_date=default_entry_date.strip() or None,
                        center_name=default_center_name.strip() or "October MPCC",
                    )
                    return idx, rows, None
                except Exception as exc:
                    err_msg = f"Error extracting {job['source_file']} (Page {job['page_number']}): {exc}"
                    err_row = make_error_row(
                        job["source_file"],
                        job["page_number"],
                        str(exc),
                        entry_date=default_entry_date.strip() or None,
                        center_name=default_center_name.strip() or "October MPCC",
                    )
                    return idx, [err_row], err_msg

            worker_count = min(max_workers, total_pages)
            status_placeholder.info(
                f"Extracting {total_pages} page(s) in parallel ({worker_count} at a time) using **{model_name}**..."
            )

            completed_count = 0
            pending_pages = {job["page_number"] for job in rendered_jobs}
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(_process_single_job, idx, job): (idx, job)
                    for idx, job in enumerate(rendered_jobs)
                }
                for future in as_completed(futures):
                    idx, job = futures[future]
                    try:
                        _, rows, err_msg = future.result()
                    except Exception as exc:
                        err_msg = f"Error extracting {job['source_file']} (Page {job['page_number']}): {exc}"
                        rows = [
                            make_error_row(
                                job["source_file"],
                                job["page_number"],
                                str(exc),
                                entry_date=default_entry_date.strip() or None,
                                center_name=default_center_name.strip() or "October MPCC",
                            )
                        ]
                    results_by_idx[idx] = rows
                    pending_pages.discard(job["page_number"])
                    if err_msg:
                        errors_to_show.append(err_msg)
                    completed_count += 1
                    progress_bar.progress(completed_count / total_pages)

                    # Save progress incrementally so Stop/interrupt never loses completed pages
                    partial_rows: list[dict[str, Any]] = []
                    for order_idx in sorted(results_by_idx.keys()):
                        partial_rows.extend(results_by_idx[order_idx])
                    partial_df = ensure_df_schema(pd.DataFrame(partial_rows, columns=RECORD_COLUMNS))
                    if not base_df.empty:
                        st.session_state["records_df"] = ensure_df_schema(
                            pd.concat([base_df, partial_df], ignore_index=True)
                        )
                    else:
                        st.session_state["records_df"] = partial_df.reset_index(drop=True)
                    save_cached_records(st.session_state["records_df"])

                    if pending_pages and len(pending_pages) <= 8:
                        waiting_str = ", ".join(str(p) for p in sorted(pending_pages))
                        status_placeholder.info(
                            f"Extracted **{completed_count} / {total_pages}** page(s)... waiting on page(s): **{waiting_str}**"
                        )
                    else:
                        status_placeholder.info(
                            f"Extracted **{completed_count} / {total_pages}** page(s)..."
                        )

            for err_msg in errors_to_show:
                st.error(err_msg)

            extracted_rows: list[dict[str, Any]] = []
            for idx in range(len(rendered_jobs)):
                extracted_rows.extend(results_by_idx.get(idx, []))

            st.session_state["appended_download"] = None
            st.session_state["editor_version"] += 1

            status_placeholder.success(
                f"Done! Processed {total_pages} page(s) and extracted {len(extracted_rows)} ID record(s)."
            )


# =============================================================================
# SECTION 2: SIDE-BY-SIDE VERIFICATION UI
# =============================================================================
st.divider()
st.subheader("2. Side-by-Side Verification & Editing")

master_df: pd.DataFrame = ensure_df_schema(st.session_state["records_df"])
page_images: list[dict[str, Any]] = st.session_state["page_images"]

if master_df.empty and not page_images:
    st.info("Upload scanned PDF files above and click **Extract IDs from PDFs** to begin.")
else:
    total_records = len(master_df)
    review_count = int(master_df["needs_review"].sum()) if total_records > 0 else 0
    verified_count = total_records - review_count

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pages Processed", len(page_images))
    m2.metric("Total IDs Extracted", total_records)
    m3.metric("Ready / Verified", verified_count)
    m4.metric(
        "Needs Review",
        review_count,
        delta=f"{review_count} flagged" if review_count > 0 else "All clear",
        delta_color="inverse" if review_count > 0 else "normal",
    )

    if review_count > 0:
        flagged_rows = master_df[master_df["needs_review"]]
        snippets = []
        for idx, row in flagged_rows.iterrows():
            who = row.get("full_name") or row.get("full_name_ar") or row.get("file_number") or f"Row {idx + 1}"
            missing_lbls = get_missing_extracted_labels(row)
            missing_str = f"Highlighted / Uncertain: **{', '.join(missing_lbls)}**" if missing_lbls else ""
            reason = row.get("notes") or ""
            detail = " — ".join(p for p in [missing_str, reason] if p) or "Marked for review"
            page_ref = f"{row.get('source_file', '')} p.{row.get('page_number', '')}".strip()
            snippets.append(f"- **{who}** ({page_ref}): {detail}")
        st.warning(
            f"**{review_count} record(s) flagged for review (uncertain readings kept & highlighted in yellow in Excel):**\n"
            + "\n".join(snippets[:8])
            + ("\n- *(Use the 'Needs Review Only' filter below to inspect all flagged rows)*" if len(snippets) > 8 else "")
        )

    col_viewer, col_table = st.columns([5, 7], gap="large")

    # --- LEFT COLUMN: Page Image Viewer ---
    current_page_entry: dict[str, Any] | None = None
    with col_viewer:
        st.markdown("#### Page Scan Viewer")
        if page_images:
            page_labels = [p["key"] for p in page_images]
            current_idx = min(st.session_state["selected_page_idx"], len(page_labels) - 1)

            selected_label = st.selectbox(
                "Jump to page",
                options=page_labels,
                index=current_idx,
                key="page_selector_box",
            )
            current_idx = page_labels.index(selected_label)
            st.session_state["selected_page_idx"] = current_idx
            current_page_entry = page_images[current_idx]
            page_key = current_page_entry["key"]

            nav1, nav2, nav3, nav4 = st.columns(4)
            with nav1:
                if st.button("◀ Prev", width="stretch", disabled=current_idx <= 0):
                    st.session_state["selected_page_idx"] = current_idx - 1
                    st.rerun()
            with nav2:
                if st.button("Next ▶", width="stretch", disabled=current_idx >= len(page_labels) - 1):
                    st.session_state["selected_page_idx"] = current_idx + 1
                    st.rerun()
            with nav3:
                if st.button("↺ -90°", width="stretch", help="Rotate preview counter-clockwise"):
                    st.session_state["page_rotations"][page_key] = (
                        st.session_state["page_rotations"].get(page_key, 0) - 90
                    ) % 360
                    save_cached_rotations(st.session_state["page_rotations"])
                    st.rerun()
            with nav4:
                if st.button("↻ +90°", width="stretch", help="Rotate preview clockwise"):
                    st.session_state["page_rotations"][page_key] = (
                        st.session_state["page_rotations"].get(page_key, 0) + 90
                    ) % 360
                    save_cached_rotations(st.session_state["page_rotations"])
                    st.rerun()

            rot = st.session_state["page_rotations"].get(page_key, 0)
            display_bytes = get_rotated_image_bytes(current_page_entry["png_bytes"], rot)
            page_rec_count = int(
                (
                    (master_df["source_file"] == current_page_entry["source_file"])
                    & (master_df["page_number"] == current_page_entry["page_number"])
                ).sum()
            )
            st.image(
                display_bytes,
                caption=f"{page_key}  •  Rotation: {rot}°  •  {page_rec_count} record(s) extracted",
                width="stretch",
            )
        else:
            st.info("No page scans loaded.")

    # --- RIGHT COLUMN: Editable Verification Table (CE-October MPCC Column Order A..R) ---
    with col_table:
        st.markdown("#### Extracted Records — CE-October MPCC Column Order (Editable)")

        filter_options = ["All Records", "Needs Review Only", "Current Page Only"]
        filter_mode = st.radio(
            "Filter rows",
            options=filter_options,
            horizontal=True,
            label_visibility="collapsed",
        )

        if filter_mode == "Needs Review Only":
            filtered_df = master_df[master_df["needs_review"]].copy()
        elif filter_mode == "Current Page Only" and current_page_entry is not None:
            filtered_df = master_df[
                (master_df["source_file"] == current_page_entry["source_file"])
                & (master_df["page_number"] == current_page_entry["page_number"])
            ].copy()
        else:
            filtered_df = master_df.copy()

        visible_indices = filtered_df.index.tolist()

        # Color-highlighted view so uncertain/empty extracted cells pop out in bright yellow
        has_any_empty_extracted = any(
            len(get_missing_extracted_labels(row)) > 0 for _, row in filtered_df.iterrows()
        )
        if not filtered_df.empty and has_any_empty_extracted:
            with st.expander("Highlighted Uncertain Cells (Yellow in Excel)", expanded=True):
                st.caption(
                    "Cells highlighted in yellow below contain uncertain readings (or empty fields) to double-check. "
                    "Edit any cell in the table below to clear its yellow highlight, or export as-is to keep it highlighted in yellow in Excel."
                )
                st.dataframe(
                    build_highlighted_preview(filtered_df),
                    width="stretch",
                    height=min(240, 42 + 36 * len(filtered_df)),
                )

        display_df = filtered_df.copy()
        display_df["review_status"] = display_df["needs_review"].map(
            lambda flag: "⚠️ Review" if bool(flag) else "✅ OK"
        )
        display_df["uncertain_summary"] = display_df.apply(
            lambda r: ", ".join(get_missing_extracted_labels(r)) or "—",
            axis=1,
        )

        editor_key = (
            f"records_editor_{filter_mode}_"
            f"{current_page_entry['key'] if (filter_mode == 'Current Page Only' and current_page_entry) else 'all'}_"
            f"{st.session_state['editor_version']}"
        )

        edited_view = st.data_editor(
            display_df,
            key=editor_key,
            width="stretch",
            height=480,
            num_rows="dynamic",
            column_config={
                "id": st.column_config.TextColumn("Id", width="small"),
                "start_time": st.column_config.TextColumn("Start time", width="small"),
                "completion_time": st.column_config.TextColumn("Completion time", help="Entry date (DD/MM/YYYY)"),
                "email": st.column_config.TextColumn("Email", width="small"),
                "staff_name": st.column_config.TextColumn("Name", width="small"),
                "center_name": st.column_config.TextColumn("اسم المركز Center Name"),
                "full_name_ar": st.column_config.TextColumn("باللغة العربية اسم المستفيد ثلاثي", width="medium"),
                "full_name": st.column_config.TextColumn("Full name in English (First three names)", width="medium"),
                "file_number": st.column_config.TextColumn("رقم ملف المفوضية"),
                "individual_number": st.column_config.TextColumn("الرقم الشخصي للمفوضية"),
                "passport_number": st.column_config.TextColumn("Passport Number رقم جواز السفر/ الرقم الوطني", width="small"),
                "gender": st.column_config.SelectboxColumn("gender النوع", options=["", "male", "female"]),
                "date_of_birth": st.column_config.TextColumn("Birthdate تاريخ الميلاد", help="Format: DD/MM/YYYY"),
                "nationality": st.column_config.TextColumn("Nationality الجنسية"),
                "phone_number": st.column_config.TextColumn("Phone number رقم الهاتف", width="small"),
                "has_disability": st.column_config.TextColumn("Do you have a disability?", width="small"),
                "disability_type": st.column_config.TextColumn("Type of disability", width="small"),
                "residence_area": st.column_config.TextColumn("محل السكن Residence area"),
                "review_status": st.column_config.TextColumn("Status", disabled=True, width="small"),
                "uncertain_summary": st.column_config.TextColumn(
                    "Highlighted / Uncertain Cells",
                    disabled=True,
                    width="medium",
                ),
                "needs_review": st.column_config.CheckboxColumn(
                    "Needs Review",
                    help="Uncheck once verified against the page scan.",
                    default=False,
                ),
                "notes": st.column_config.TextColumn("Notes", width="medium"),
                "source_file": st.column_config.TextColumn("Source File"),
                "page_number": st.column_config.NumberColumn("Page", step=1, min_value=1),
            },
            # Exact CE-October MPCC sheet columns A..R first, then review/tracking helpers
            column_order=[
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
                "review_status",
                "uncertain_summary",
                "needs_review",
                "notes",
                "source_file",
                "page_number",
            ],
        )

        prev_records_json = master_df.where(pd.notna(master_df), None).to_json(force_ascii=False)
        updated_master = merge_filtered_edits(master_df, visible_indices, edited_view)
        st.session_state["records_df"] = updated_master
        new_records_json = updated_master.where(pd.notna(updated_master), None).to_json(force_ascii=False)
        if new_records_json != prev_records_json:
            save_cached_records(updated_master)
        master_df = updated_master

        if review_count > 0:
            if st.button("Mark All Visible Rows as Verified", help="Clears needs_review and yellow cell highlights on currently visible rows"):
                st.session_state["records_df"].loc[visible_indices, "needs_review"] = False
                st.session_state["records_df"].loc[visible_indices, "uncertain_fields"] = ""
                save_cached_records(st.session_state["records_df"])
                st.session_state["editor_version"] += 1
                st.rerun()


# =============================================================================
# SECTION 3: EXCEL EXPORT (NEW FILE & APPEND TO EXISTING FILE)
# =============================================================================
st.divider()
st.subheader("3. Export Verified Records to Excel (`.xlsx`)")

if master_df.empty:
    st.info("Extract or add at least one record above to enable Excel export.")
else:
    export_tab_new, export_tab_append = st.tabs(
        ["Download as New Excel (.xlsx)", "Append to Existing Excel File (.xlsx)"]
    )

    # --- TAB 1: Download as New Excel ---
    with export_tab_new:
        col_fname, col_extra = st.columns([2, 2])
        with col_fname:
            default_filename = f"october_mpcc_ids_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
            out_filename = st.text_input("Output file name", value=default_filename)
            if not out_filename.lower().endswith(".xlsx"):
                out_filename += ".xlsx"
        with col_extra:
            include_tracking = st.checkbox(
                "Also include extra tracking columns (Issue/Expiry Date, Needs Review, Notes, Source File, Page)",
                value=False,
                help="Leave unchecked for the exact 18 columns (A–R) of the CE-October MPCC sheet.",
            )

        excel_bytes = export_new_excel(
            master_df,
            include_tracking_columns=include_tracking,
        )

        st.download_button(
            label=f"Download New Excel ({len(master_df)} row(s))",
            data=excel_bytes,
            file_name=out_filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

    # --- TAB 2: Append to Existing Excel ---
    with export_tab_append:
        st.caption(
            "Appends verified rows directly into the first empty row of your existing **CE-October MPCC** `.xlsx` "
            "by matching column headers (A–R). Existing rows, formatting, formulas, and dropdowns are preserved; "
            "all dates stay `DD/MM/YYYY`."
        )

        append_mode = st.radio(
            "Select existing Excel source",
            options=["Upload Existing .xlsx", "Local File Path on Disk"],
            horizontal=True,
        )

        if append_mode == "Upload Existing .xlsx":
            existing_upload = st.file_uploader(
                "Upload target Excel file (.xlsx)",
                type=["xlsx"],
                key="existing_xlsx_uploader",
            )
            if existing_upload is not None:
                raw_bytes = existing_upload.getvalue()
                try:
                    sheets, active_sheet = inspect_workbook(raw_bytes)
                    chosen_sheet = st.selectbox(
                        "Target Worksheet",
                        options=sheets,
                        index=sheets.index(active_sheet),
                        key="upload_sheet_select",
                    )
                    preview = preview_append_mapping(raw_bytes, sheet_name=chosen_sheet)
                    st.info(
                        f"**Detected:** {preview['detected_format']}  •  "
                        f"**Sheet:** `{preview['sheet_name']}`  •  "
                        f"**Insert starting at Row:** `{preview['next_row']}`  •  "
                        f"**Matched Columns ({preview['total_matched']}):** "
                        + (", ".join(preview["matched_fields"]) or "None")
                    )

                    if st.button(
                        f"Append {len(master_df)} Row(s) to Uploaded Workbook",
                        type="primary",
                        disabled=preview["total_matched"] == 0,
                    ):
                        result = append_to_existing_excel(
                            source=raw_bytes,
                            df=master_df,
                            sheet_name=chosen_sheet,
                            save_in_place=False,
                        )
                        st.session_state["appended_download"] = {
                            "bytes": result["bytes"],
                            "filename": f"{Path(existing_upload.name).stem}_updated.xlsx",
                            "rows_added": result["rows_added"],
                            "start_row": result["start_row"],
                            "sheet_name": result["sheet_name"],
                        }

                    dl_info = st.session_state.get("appended_download")
                    if dl_info:
                        st.success(
                            f"Prepared updated workbook: added **{dl_info['rows_added']}** row(s) "
                            f"starting at row **{dl_info['start_row']}** on sheet `{dl_info['sheet_name']}`."
                        )
                        st.download_button(
                            label=f"Download Updated Excel ({dl_info['filename']})",
                            data=dl_info["bytes"],
                            file_name=dl_info["filename"],
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            type="primary",
                        )
                except Exception as exc:
                    st.error(f"Could not inspect Excel file: {exc}")

        else:
            local_path_str = st.text_input(
                "Local Excel file path (.xlsx)",
                placeholder=r"C:\Users\OS\Downloads\Data entry\CE-October MPCC.xlsx",
            ).strip().strip('"')

            create_backup = st.checkbox(
                "Create timestamped backup copy before modifying file",
                value=True,
            )

            if local_path_str:
                target_path = Path(local_path_str)
                if not target_path.exists():
                    st.warning("File does not exist at that path.")
                elif target_path.suffix.lower() != ".xlsx":
                    st.warning("Please specify a `.xlsx` file.")
                else:
                    try:
                        sheets, active_sheet = inspect_workbook(target_path)
                        chosen_sheet = st.selectbox(
                            "Target Worksheet",
                            options=sheets,
                            index=sheets.index(active_sheet),
                            key="local_sheet_select",
                        )
                        preview = preview_append_mapping(target_path, sheet_name=chosen_sheet)
                        st.info(
                            f"**Detected:** {preview['detected_format']}  •  "
                            f"**Sheet:** `{preview['sheet_name']}`  •  "
                            f"**Insert starting at Row:** `{preview['next_row']}`  •  "
                            f"**Matched Columns ({preview['total_matched']}):** "
                            + (", ".join(preview["matched_fields"]) or "None")
                        )

                        if st.button(
                            f"Append {len(master_df)} Row(s) to Local File",
                            type="primary",
                            disabled=preview["total_matched"] == 0,
                        ):
                            result = append_to_existing_excel(
                                source=target_path,
                                df=master_df,
                                sheet_name=chosen_sheet,
                                save_in_place=True,
                                create_backup=create_backup,
                            )
                            backup_msg = (
                                f" Backup saved to `{result['backup_path']}`."
                                if result["backup_path"]
                                else ""
                            )
                            st.success(
                                f"Appended **{result['rows_added']}** row(s) starting at row "
                                f"**{result['start_row']}** in `{target_path.name}` (sheet `{result['sheet_name']}`).{backup_msg}"
                            )
                    except PermissionError:
                        st.error(
                            "Permission denied. Close the Excel file in Microsoft Excel before appending."
                        )
                    except Exception as exc:
                        st.error(f"Failed to append to local Excel file: {exc}")
