"""Streamlit UI. Start with `uv run streamlit run src/docugraph/ui/app.py`.

All business logic stays in the backend; this page only calls the HTTP API.
"""

from datetime import UTC, datetime

import streamlit as st

from docugraph.config import Settings
from docugraph.ui.answers import (
    PAGE_NOTE,
    markdown_text,
    run_details,
    source_documents,
    source_title,
    status_notice,
)
from docugraph.ui.client import ApiClient, ApiError
from docugraph.ui.documents import (
    RETRY_HINT,
    completed_ids,
    document_entries,
    document_labels,
    escape_markdown,
    has_active_imports,
    next_selection,
    upload_files,
)

POLL_SECONDS = 2.0
SELECTION_KEY = "selected_document_ids"
# Document names as the list shows them, so that sources name documents the same way.
LABELS_KEY = "document_labels"


def api_client() -> ApiClient:
    # One client per browser session, created on first use.
    if "api_client" not in st.session_state:
        st.session_state.api_client = ApiClient.for_url(Settings().api_url)
    return st.session_state.api_client


def upload_section(client: ApiClient) -> None:
    st.header("Import")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
        submitted = st.form_submit_button("Import")
    if submitted and files:
        with st.spinner("Uploading..."):
            st.session_state.upload_notices = upload_files(
                client, [(file.name, file.getvalue()) for file in files]
            )
        st.session_state.polling = True
    for notice in st.session_state.get("upload_notices", []):
        getattr(st, notice.level)(escape_markdown(notice.text))


def document_panel(client: ApiClient) -> None:
    """Document list, import status and selection; refreshes itself while imports run."""
    st.header("Documents")
    try:
        documents = client.list_documents()
    except ApiError as error:
        st.error(escape_markdown(f"Could not load the documents: {error}"))
        if error.backend_unavailable:
            # The backend may still be starting (the UI starts faster): keep refreshing
            # until it answers, instead of waiting for a page reload.
            st.caption(f"Trying again every {POLL_SECONDS:.0f} s.")
            if not st.session_state.get("polling", False):
                st.session_state.polling = True
                st.rerun()
        return
    active = has_active_imports(documents)
    if active != st.session_state.get("polling", False):
        # Start or stop the automatic refresh, which is set when the panel is created.
        st.session_state.polling = active
        st.rerun()
    st.session_state[LABELS_KEY] = document_labels(documents)
    if not documents:
        st.info("No documents yet. Import a PDF above.")
        return
    completed = completed_ids(documents)
    selected = next_selection(
        st.session_state.get(SELECTION_KEY), st.session_state.get("known_completed"), completed
    )
    st.session_state.known_completed = completed
    chosen = []
    entries = document_entries(documents, datetime.now(UTC))
    for document, entry in zip(documents, entries, strict=True):
        if document["id"] in completed:
            key = f"search_document_{document['id']}"
            # Streamlit drops the state of widgets that were not drawn in a run (e.g. while
            # the API was unreachable); the stored selection is the source of truth then.
            if key not in st.session_state:
                st.session_state[key] = document["id"] in selected
            if st.checkbox(entry.markdown, key=key, help="Search this completed document."):
                chosen.append(document["id"])
        else:
            st.markdown(entry.markdown)
        if entry.error:
            # Plain text: error messages are shown literally, not as Markdown.
            st.text(entry.error)
    st.session_state[SELECTION_KEY] = chosen
    if any(entry.error for entry in entries):
        st.caption(RETRY_HINT)
    if active:
        st.caption("Imports run one at a time; the list refreshes automatically.")

    if not completed:
        st.caption("No document is ready to search yet.")
        return
    if not chosen:
        st.warning("No document selected; questions would not search any document.")


def question_section(client: ApiClient) -> None:
    with st.form("question"):
        question = st.text_area("Question", placeholder="Ask about the selected documents")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
            return
        # Never None: that would make the API search all documents, not the selection.
        document_ids = st.session_state.get(SELECTION_KEY, [])
        # No streaming: the answer is shown only after its citations have been checked.
        waiting = (
            "Searching the selected documents and generating the answer. The first question "
            "can take longer while the model loads."
        )
        with st.spinner(waiting, show_time=True):
            # Kept in the session so that the answer stays visible when the page reruns.
            try:
                st.session_state.answer = client.ask(question, document_ids)
                st.session_state.question_error = None
            except ApiError as error:
                st.session_state.answer = None
                st.session_state.question_error = f"Could not answer the question: {error}"
    if st.session_state.get("question_error"):
        st.error(escape_markdown(st.session_state.question_error))
    elif st.session_state.get("answer"):
        show_answer(st.session_state.answer)


def show_answer(answer: dict) -> None:
    st.markdown(f"**Question:** {markdown_text(answer['question'])}")
    notice = status_notice(answer)
    getattr(st, notice.level)(escape_markdown(notice.text))
    if answer["status"] != "insufficient_evidence":
        st.markdown(markdown_text(answer["text"]))
    if answer["not_searchable"]:
        st.caption(
            f"{len(answer['not_searchable'])} selected document(s) not searched: not "
            "imported completely."
        )
    if answer["citations"]:
        st.subheader("Sources")
        st.caption(PAGE_NOTE)
        documents = source_documents(answer["citations"], st.session_state.get(LABELS_KEY, {}))
        for citation in answer["citations"]:
            with st.expander(source_title(citation, documents[citation["document_id"]])):
                if citation["headings"]:
                    st.caption(escape_markdown(" › ".join(citation["headings"])))
                st.markdown(markdown_text(citation["text"]))
    st.caption(escape_markdown(run_details(answer)))


def main() -> None:
    st.set_page_config(page_title="DocuGraph AI", layout="wide")
    st.title("DocuGraph AI")
    client = api_client()
    with st.sidebar:
        upload_section(client)
        poll = POLL_SECONDS if st.session_state.get("polling", False) else None
        st.fragment(run_every=poll)(document_panel)(client)
    # After the sidebar, so that a question uses the selection of this run.
    question_section(client)


main()
