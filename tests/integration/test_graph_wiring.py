from __future__ import annotations

import pytest

from conftest import SRC


@pytest.mark.integration
def test_compiled_graph_streams_with_stubbed_nodes(monkeypatch, sample_documents):
    # Patch the node functions where graph_build looks them up.
    import graph_build

    def retrieve(state):
        return {"question": state["question"], "documents": sample_documents}

    def grade_documents(state):
        return {
            "question": state["question"],
            "documents": state["documents"],
            "web_search": "No",
        }

    def decide_to_generate(_state):
        return "generate"

    def generate(state):
        return {
            "question": state["question"],
            "documents": state["documents"],
            "generation": {"answer": "ok"},
        }

    def check_hallucinating(_state):
        return "supported_and_useful"

    monkeypatch.setattr(graph_build, "retrieve", retrieve)
    monkeypatch.setattr(graph_build, "grade_documents", grade_documents)
    monkeypatch.setattr(graph_build, "decide_to_generate", decide_to_generate)
    monkeypatch.setattr(graph_build, "generate", generate)
    monkeypatch.setattr(graph_build, "check_hallucinating", check_hallucinating)

    graph = graph_build.build_graph()

    last_state = None
    for event in graph.stream({"question": "q"}):
        for _node, state in event.items():
            last_state = state

    assert last_state is not None
    assert last_state["generation"] == {"answer": "ok"}


def test_app_shows_answer_and_documents(monkeypatch, sample_documents):
    """The page must merge partial updates: `generate` returns no documents."""
    import graph_build
    from streamlit.testing.v1 import AppTest

    class FakeGraph:
        def stream(self, _state):
            yield {"retrieve": {"documents": sample_documents}}
            yield {"generate": {"generation": {"answer": "Leash your pets."}}}

    monkeypatch.setattr(graph_build, "build_graph", lambda: FakeGraph())
    page = AppTest.from_file(str(SRC / "app.py")).run()
    page.text_input[0].set_value("pets?").run()

    assert not page.exception
    assert "Leash your pets." in [m.value for m in page.markdown]
    labels = [e.label for e in page.expander]
    assert any("bylaws_2022.pdf" in label for label in labels)
