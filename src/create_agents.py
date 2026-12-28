"""LLM agents (prompt | model | JSON parser) used by the workflow."""

from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate


def initiate_chat_ollama(local_llm="llama3.1"):
    """Return a deterministic ChatOllama model that replies in JSON."""
    chat_ollama = ChatOllama(model=local_llm, format="json", temperature=0)
    return chat_ollama


def create_retrieval_grader_agent(base_llm: ChatOllama):
    """Grade whether a retrieved document is relevant to the question."""
    prompt = PromptTemplate(
        template="""<|begin_of_text|><|start_header_id|>system<|end_header_id|> You are a grader assessing relevance 
        of a retrieved document to a user question. If the document contains keywords related to the user question, 
        grade it as relevant. It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question. \n
        Provide the binary score as a JSON with a single key 'score' and no premable or explanation.
         <|eot_id|><|start_header_id|>user<|end_header_id|>
        Here is the retrieved document: \n\n {documents} \n\n
        Here is the user question: {question} \n <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """,
        input_variables=["question", "documents"],
    )

    retrieval_grader = prompt | base_llm | JsonOutputParser()
    return retrieval_grader


def create_generate_agent(base_llm: ChatOllama):
    """Answer the question from the retrieved context."""
    prompt = PromptTemplate(
        template="""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are a specialized legal assistant for HOA and Strata document analysis. 
        Your goal is to provide accurate answers based **only** on the provided context.

        Rules:
        1. If the answer is not contained within the context, state: "I cannot find the answer in the provided documents."
        2. **Citations are mandatory:** You must include the document name, section number, and date (e.g., "Bylaws 2022, Sec 4.1") for every factual claim.
        3. Length: Maximum 3 sentences. 
        4. Style: Professional, objective, and concise.<|eot_id|>
        <|start_header_id|>user<|end_header_id|>
        CONTEXT: {context}
        QUESTION: {question}<|eot_id|>
        <|start_header_id|>assistant<|end_header_id|>""",
        input_variables=["question", "context"],
    )

    generate = prompt | base_llm | JsonOutputParser()
    return generate


def create_hallucination_grader_agent(base_llm):
    """Grade whether an answer is grounded in the documents."""
    prompt = PromptTemplate(
        template="""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are a strict grader evaluating "hallucinations." 
    Your goal is to determine if an answer is strictly grounded in the provided facts.
    - If every claim in the answer is supported by the facts, return {{"score": "yes"}}.
    - If any part of the answer is NOT supported, or if it introduces outside information, return {{"score": "no"}}.
    Provide the binary score as a JSON object with a single key 'score'. Do not include preamble, thoughts, or explanations.
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    FACTS:
    {documents}

    ANSWER TO GRADE:
    {generation}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>""",
        input_variables=["documents", "generation"],
    )

    hallucination_grader = prompt | base_llm | JsonOutputParser()
    return hallucination_grader


def create_answer_grader_agent(base_llm):
    """Grade whether an answer is useful for resolving the question."""
    prompt = PromptTemplate(
        template="""<|begin_of_text|><|start_header_id|>system<|end_header_id|> You are a grader assessing whether an 
        answer is useful to resolve a question. Give a binary score 'yes' or 'no' to indicate whether the answer is 
        useful to resolve a question. Provide the binary score as a JSON with a single key 'score' and no preamble or explanation.
        <|eot_id|><|start_header_id|>user<|end_header_id|> Here is the answer:
        \n ------- \n
        {generation} 
        \n ------- \n
        Here is the question: {question} <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """,
        input_variables=["generation", "question"],
    )

    answer_grader = prompt | base_llm | JsonOutputParser()

    return answer_grader


def create_question_router_agent(base_llm: ChatOllama):
    """Route a question to the vector store or web search.

    The prompt still lists the original demo topics (LLM agents, prompt
    engineering, adversarial attacks), so it is not used by the graph yet.
    """
    prompt = PromptTemplate(
        template="""<|begin_of_text|><|start_header_id|>system<|end_header_id|> You are an expert at routing a 
    user question to a vectorstore or web search. Use the vectorstore for questions on LLM agents, 
    prompt engineering, and adversarial attacks. You do not need to be stringent with the keywords 
    in the question related to these topics. Otherwise, use web-search. Give a binary choice 'web_search' 
    or 'vectorstore' based on the question. Return the a JSON with a single key 'datasource' and 
    no premable or explanation. Question to route: {question} <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """,
        input_variables=["question"],
    )

    question_router = prompt | base_llm | JsonOutputParser()

    return question_router
