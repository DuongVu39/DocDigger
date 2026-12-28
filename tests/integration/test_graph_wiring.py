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


def _stub_workflow(monkeypatch, documents, *, grounded, useful, pass_on=None):
    """Stub every external call; return a list that records each generation."""
    import langgraph_process as lgp

    answers = []

    class Agent:
        def __init__(self, reply):
            self.invoke = lambda _payload: reply()

    def answer():
        answers.append(len(answers) + 1)
        return {"answer": f"attempt {len(answers)}"}

    def grade(value):
        return lambda: {"score": "yes" if len(answers) == pass_on else value}

    class Retriever:
        def get_relevant_documents(self, _question):
            return list(documents)

    monkeypatch.setattr(lgp, "_load_retriever", Retriever)
    monkeypatch.setattr(lgp, "initiate_chat_ollama", lambda: None)
    for name, reply in {
        "create_retrieval_grader_agent": lambda: {"score": "yes"},
        "create_generate_agent": answer,
        "create_hallucination_grader_agent": grade(grounded),
        "create_answer_grader_agent": grade(useful),
    }.items():
        monkeypatch.setattr(lgp, name, lambda _llm, reply=reply: Agent(reply))
    monkeypatch.setattr(
        lgp, "TavilySearchResults", lambda k: Agent(lambda: [{"content": "web"}])
    )
    return answers


@pytest.mark.integration
@pytest.mark.parametrize(("grounded", "useful"), [("no", "no"), ("yes", "no")])
def test_graph_errors_after_three_retries(
    monkeypatch, sample_documents, grounded, useful
):
    import graph_build
    import langgraph_process as lgp

    answers = _stub_workflow(
        monkeypatch, sample_documents, grounded=grounded, useful=useful
    )
    with pytest.raises(lgp.MaxRetriesExceededError, match="after 3 retries"):
        graph_build.build_graph().invoke({"question": "q"})
    assert len(answers) == 4  # the first answer plus three retries


@pytest.mark.integration
def test_graph_accepts_answer_on_last_retry(monkeypatch, sample_documents):
    import graph_build

    _stub_workflow(monkeypatch, sample_documents, grounded="no", useful="no", pass_on=4)
    result = graph_build.build_graph().invoke({"question": "q"})
    assert result["generation"] == {"answer": "attempt 4"}


@pytest.mark.integration
def test_app_shows_error_when_retries_run_out(monkeypatch, sample_documents):
    from streamlit.testing.v1 import AppTest

    _stub_workflow(monkeypatch, sample_documents, grounded="no", useful="no")
    page = AppTest.from_file(str(SRC / "app.py")).run()
    page.text_input[0].set_value("pets?").run()

    assert not page.exception
    assert "after 3 retries" in page.error[0].value
    assert not page.subheader  # the rejected answer is not shown
