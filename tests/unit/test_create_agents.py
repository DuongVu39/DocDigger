from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from create_agents import create_generate_agent


def test_generate_prompt_asks_for_answer_key():
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt.to_string())
        return '{"answer": "Pets must be leashed."}'

    agent = create_generate_agent(RunnableLambda(fake_llm))
    out = agent.invoke({"context": "CTX", "question": "Are pets allowed?"})

    assert out == {"answer": "Pets must be leashed."}
    system, user = prompts[0].split("<|start_header_id|>user<|end_header_id|>")
    assert 'single key "answer"' in system
    assert '{"answer": "..."}' in system  # braces must be escaped in the template
    assert "CONTEXT: CTX" in user
    assert "QUESTION: Are pets allowed?" in user
