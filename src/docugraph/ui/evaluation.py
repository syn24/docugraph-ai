"""Evaluation view. Start with `uv run streamlit run src/docugraph/ui/evaluation.py`.

Shows the stored evaluation runs from the backend API; it neither runs nor scores anything.
"""

import streamlit as st

from docugraph.config import Settings
from docugraph.ui.client import ApiClient, ApiError
from docugraph.ui.documents import escape_markdown
from docugraph.ui.runs import (
    SAMPLE_NOTE,
    case_details,
    case_rows,
    case_title,
    filter_cases,
    outcomes,
    percent,
    run_rows,
)

RUN_COMMAND = "uv run python -m docugraph.evaluation.run"


def main() -> None:
    st.set_page_config(page_title="DocuGraph AI – Evaluation", layout="wide")
    st.title("Evaluation runs")

    if "api_client" not in st.session_state:
        st.session_state.api_client = ApiClient.for_url(Settings().api_url)
    client: ApiClient = st.session_state.api_client

    try:
        runs = client.list_runs()
    except ApiError as error:
        st.error(escape_markdown(f"Could not load the runs: {error}"))
        return
    if not runs:
        st.info(f"No evaluation runs yet. Start one with `{RUN_COMMAND}`.")
        return

    st.caption(SAMPLE_NOTE)
    st.dataframe(run_rows(runs), hide_index=True)

    run_id = st.selectbox("Run", [run["run_id"] for run in runs])
    try:
        record = client.get_run(run_id)
    except ApiError as error:
        st.error(escape_markdown(f"Could not load run {run_id}: {error}"))
        return

    retrieval, scores = record["retrieval_summary"], record["score_summary"]
    columns = st.columns(5)
    columns[0].metric("Recall@5", percent(retrieval["recall_at"].get("5")))
    columns[1].metric("MRR", f"{retrieval['mrr']:.2f}")
    columns[2].metric("Correct", percent(scores["correct_rate"]))
    columns[3].metric("Correct refusals", percent(scores["correct_refusal_rate"]))
    columns[4].metric("False refusals", percent(scores["false_refusal_rate"]))
    gaps = ", ".join(retrieval["extraction_gaps"]) or "none"
    st.caption(
        escape_markdown(
            f"{retrieval['cases']} answerable cases in the retrieval metrics; "
            f"extraction gaps: {gaps}. "
            f"Pending assessments: {scores['outcomes'].get('pending', 0)}. "
            f"Invalid model replies: {', '.join(record['errors']) or 'none'}. "
            f"Duration {record['seconds']:.0f} s."
        )
    )
    with st.expander("Configuration and environment"):
        st.json({"config": record["config"], "environment": record["environment"]}, expanded=False)
        st.json({"documents": record["documents"]}, expanded=False)

    cases = record["cases"]
    left, right = st.columns(2)
    outcome_filter = left.multiselect("Outcome", outcomes(cases))
    languages = right.multiselect("Language", sorted({case["language"] for case in cases}))
    shown = filter_cases(cases, outcome_filter, languages)
    st.dataframe(case_rows(shown), hide_index=True)
    try:
        st.download_button(
            "Download cases as CSV",
            data=client.run_cases_csv(run_id),
            file_name=f"{run_id}-cases.csv",
            mime="text/csv",
        )
    except ApiError as error:
        st.warning(escape_markdown(f"CSV not available: {error}"))
    for case in shown:
        with st.expander(escape_markdown(case_title(case))):
            st.markdown(case_details(case))


main()
