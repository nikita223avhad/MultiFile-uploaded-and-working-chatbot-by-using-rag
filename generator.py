from model import get_llm

llm = get_llm()


def generate_answer(question, history, collection):

    results = collection.query(
        query_texts=[question],
        n_results=2
    )

    context = "\n".join(results["documents"][0])

    prompt = f"""
You are a helpful AI assistant.

Answer the question using only the provided context.

Question:
{question}

Context:
{context}

Chat History:
{history}

Provide a concise answer.
"""

    response = llm.invoke(prompt)

    return response.content, context