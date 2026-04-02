import pandas as pd
import streamlit as st
from classifier import classify_batch
from config import BATCH_SIZE


def process_all_responses(
    df: pd.DataFrame,
    response_column: str,
    themes: list[str],
    model: str,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Process all survey responses in batches and return enriched DataFrame."""
    responses = df[response_column].astype(str).tolist()
    all_classifications = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    total_batches = (len(responses) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(responses))
        batch = responses[start:end]

        status_text.text(f"Classifying batch {batch_idx + 1} of {total_batches}...")

        try:
            result = classify_batch(batch, themes, model=model)
            for classification in result.classifications:
                global_index = start + classification.response_index
                all_classifications.append({
                    "original_index": global_index,
                    "themes": [t.theme for t in classification.assigned_themes],
                    "confidences": {t.theme: t.confidence for t in classification.assigned_themes},
                    "reasonings": {t.theme: t.reasoning for t in classification.assigned_themes},
                    "no_match": classification.no_theme_match,
                })
        except Exception as e:
            st.error(f"Error in batch {batch_idx + 1}: {e}")
            for i in range(start, end):
                all_classifications.append({
                    "original_index": i,
                    "themes": [],
                    "confidences": {},
                    "reasonings": {},
                    "no_match": False,
                    "error": str(e),
                })

        progress_bar.progress((batch_idx + 1) / total_batches)

    progress_bar.empty()
    status_text.empty()

    return _merge_results(df, all_classifications, themes)


def _merge_results(
    df: pd.DataFrame,
    all_classifications: list[dict],
    themes: list[str],
) -> pd.DataFrame:
    """Merge classification results back into the original DataFrame."""
    result_df = df.copy()

    for theme in themes:
        result_df[f"Theme: {theme}"] = 0

    result_df["Assigned Themes"] = ""
    result_df["Top Confidence"] = 0.0
    result_df["Classification Notes"] = ""

    for cls in all_classifications:
        idx = cls["original_index"]
        if idx >= len(result_df):
            continue

        theme_names = cls["themes"]
        result_df.at[idx, "Assigned Themes"] = ", ".join(theme_names)

        for theme in theme_names:
            col_name = f"Theme: {theme}"
            if col_name in result_df.columns:
                result_df.at[idx, col_name] = 1

        if cls["confidences"]:
            result_df.at[idx, "Top Confidence"] = round(max(cls["confidences"].values()), 2)

        if cls.get("error"):
            result_df.at[idx, "Classification Notes"] = f"ERROR: {cls['error']}"
        elif cls["no_match"]:
            result_df.at[idx, "Classification Notes"] = "No theme match"

    return result_df
