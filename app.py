import streamlit as st
import pandas as pd
from batch_processor import process_all_responses
from config import ANTHROPIC_API_KEY

st.set_page_config(page_title="Survey Classifier", layout="wide")

# --- Password Gate ---
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    st.title("Survey Response Classifier")
    password = st.text_input("Enter password to access the app", type="password")
    if password:
        if password == st.secrets.get("app_password", ""):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()

st.title("Survey Response Classifier")

if not ANTHROPIC_API_KEY or ANTHROPIC_API_KEY == "your-api-key-here":
    st.error("Set your ANTHROPIC_API_KEY in secrets before running.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")

    uploaded_file = st.file_uploader("Upload survey CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state["df"] = df
        except Exception as e:
            st.error(f"Could not parse CSV: {e}")

    if "df" in st.session_state:
        df = st.session_state["df"]
        columns = df.columns.tolist()

        response_col = st.selectbox(
            "Which column contains survey responses?", columns
        )

        themes_text = st.text_area(
            "Define your themes (one per line)",
            placeholder="Customer Service\nProduct Quality\nPricing\nDelivery Speed",
            height=200,
        )

        model = st.selectbox(
            "AI Model",
            ["claude-haiku-4-5", "claude-sonnet-4-6"],
            format_func=lambda x: (
                "Haiku 4.5 (Fast, Low Cost)" if "haiku" in x
                else "Sonnet 4.6 (Higher Accuracy)"
            ),
        )

        batch_size = st.slider("Responses per batch", min_value=3, max_value=20, value=10)

        # Cost estimate
        themes = []
        if themes_text and themes_text.strip():
            themes = [t.strip() for t in themes_text.strip().split("\n") if t.strip()]
            num_responses = len(df)
            est_input_tokens = num_responses * 300
            est_output_tokens = num_responses * 150
            if "haiku" in model:
                cost = (est_input_tokens * 1.0 + est_output_tokens * 5.0) / 1_000_000
            else:
                cost = (est_input_tokens * 3.0 + est_output_tokens * 15.0) / 1_000_000
            st.info(f"Estimated cost: ${cost:.2f} for {num_responses} responses")

        run_button = st.button("Run Classification", type="primary", disabled=not themes)
    else:
        run_button = False

# --- Main Area ---
if "df" in st.session_state:
    st.subheader("Data Preview")
    st.dataframe(st.session_state["df"].head(10), use_container_width=True)
    st.caption(f"{len(st.session_state['df'])} rows total")

# Run classification
if run_button and themes:
    # Validate
    non_empty = st.session_state["df"][response_col].dropna()
    if len(non_empty) == 0:
        st.error("The selected column has no data.")
    else:
        results_df = process_all_responses(
            st.session_state["df"], response_col, themes, model, batch_size
        )
        st.session_state["results"] = results_df
        st.session_state["themes_used"] = themes

# Display results
if "results" in st.session_state:
    results_df = st.session_state["results"]
    themes_used = st.session_state.get("themes_used", [])

    # Theme summary
    st.subheader("Theme Summary")
    theme_counts = {}
    for theme in themes_used:
        col = f"Theme: {theme}"
        if col in results_df.columns:
            theme_counts[theme] = int(results_df[col].sum())

    no_match_count = int((results_df["Classification Notes"] == "No theme match").sum())
    error_count = int(results_df["Classification Notes"].str.startswith("ERROR").sum())

    if theme_counts:
        summary_df = pd.DataFrame(
            {"Theme": list(theme_counts.keys()), "Responses": list(theme_counts.values())}
        ).sort_values("Responses", ascending=False)
        st.bar_chart(summary_df, x="Theme", y="Responses")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Responses", len(results_df))
    col2.metric("No Theme Match", no_match_count)
    col3.metric("Errors", error_count)

    # Full results table
    st.subheader("Classification Results")
    st.dataframe(results_df, use_container_width=True)

    # Explore by theme
    if theme_counts:
        st.subheader("Explore by Theme")
        selected_theme = st.selectbox(
            "Select a theme to view its responses",
            list(theme_counts.keys()),
        )
        if selected_theme:
            col_name = f"Theme: {selected_theme}"
            filtered = results_df[results_df[col_name] == 1]
            st.dataframe(filtered, use_container_width=True)
            st.caption(f"{len(filtered)} responses matched '{selected_theme}'")

    # Download
    csv_data = results_df.to_csv(index=False)
    st.download_button(
        "Download Results as CSV",
        csv_data,
        "classified_results.csv",
        "text/csv",
    )
