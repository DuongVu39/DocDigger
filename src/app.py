"""Streamlit chat front end for the DocDigger workflow."""

from pprint import pformat

import streamlit as st

from graph_build import build_graph
from langgraph_process import MaxRetriesExceededError


def render_documents(docs):
    if not docs:
        st.info("No documents were used for this question.")
        return

    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        source = meta.get("source") or meta.get("path") or f"Document {i}"
        doc_type = meta.get("doc_type", "unknown")
        year = meta.get("year")

        with st.expander(f"{i}. {source} ({doc_type}{f', {year}' if year else ''})"):
            st.write(
                doc.page_content[:1000]
                + ("..." if len(doc.page_content) > 1000 else "")
            )
            st.json(meta)


def main():
    st.set_page_config(page_title="DocDigger HOA RAG", layout="wide")
    st.title("DocDigger – HOA / Strata Assistant")

    if "graph_app" not in st.session_state:
        st.session_state["graph_app"] = build_graph()

    with st.sidebar:
        st.header("Configuration")
        st.markdown("""
            - Ensure your HOA documents are indexed using `src/index_hoa_docs.py`.
            - The app reads vector store locations from `conf/local/hoa_index.yml`
              (or `HOA_INDEX_CONFIG` environment variable).
            """)

    user_question = st.text_input("Ask a question about your HOA documents:")

    if user_question:
        app = st.session_state["graph_app"]
        with st.spinner("Thinking..."):
            # Nodes return partial updates, so merge them into the full state.
            final_state = {}
            debug_events = []
            try:
                for event in app.stream({"question": user_question}):
                    debug_events.append(event)
                    for update in event.values():
                        final_state.update(update)
            except MaxRetriesExceededError as exc:
                st.error(f"{exc} Try rephrasing your question.")
                return

        if not final_state:
            st.error("The workflow did not return any state.")
            return

        generation = final_state.get("generation")
        documents = final_state.get("documents", [])

        st.subheader("Answer")
        if isinstance(generation, dict) and "answer" in generation:
            st.markdown(generation["answer"])
        else:
            st.markdown(str(generation))

        st.subheader("Document context")
        render_documents(documents)

        with st.expander("Advanced – workflow details"):
            st.write("Raw node outputs from the LangGraph run:")
            for event in debug_events:
                st.text(pformat(event))


if __name__ == "__main__":
    main()
