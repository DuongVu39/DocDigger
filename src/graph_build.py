"""Build the DocDigger LangGraph workflow and run it from the command line."""

import argparse
import logging
import os
import sys

from langgraph.graph import END, StateGraph

from langgraph_process import (
    GraphState,
    MaxRetriesExceededError,
    check_hallucinating,
    decide_to_generate,
    generate,
    grade_documents,
    retrieve,
    web_search,
)

logger = logging.getLogger(__name__)

DEFAULT_QUESTION = "What are the pet restrictions in my building?"


def build_graph():
    """Wire the nodes together and return the compiled workflow.

    Every question starts at the HOA index; web search is only a fallback.
    """
    workflow = StateGraph(GraphState)

    workflow.add_node("websearch", web_search)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_document", grade_documents)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_document")
    workflow.add_conditional_edges(
        "grade_document",
        decide_to_generate,
        {
            "generate": "generate",
            "websearch": "websearch",
        },
    )
    workflow.add_edge("websearch", "generate")
    workflow.add_conditional_edges(
        "generate",
        check_hallucinating,
        {
            "supported_and_useful": END,
            "supported_but_not_useful": "websearch",
            "unsupported": "websearch",
        },
    )

    return workflow.compile()


def _tracing_callbacks() -> list:
    """Return a Langfuse callback when it is configured and installed."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError as exc:
        logger.warning("Langfuse tracing is disabled: %s", exc)
        return []
    return [CallbackHandler()]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Ask DocDigger a single question.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    args = parser.parse_args()

    generation = None
    config = {"callbacks": _tracing_callbacks()}
    try:
        for event in build_graph().stream({"question": args.question}, config=config):
            for node, update in event.items():
                logger.info("Finished processing %s", node)
                generation = update.get("generation", generation)
    except MaxRetriesExceededError as exc:
        sys.exit(f"Error: {exc}")

    print(generation)


if __name__ == "__main__":
    main()
