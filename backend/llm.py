"""
llm.py — LLM interaction for RAG
Builds a grounded prompt from retrieved chunks and streams the response
"""
import os
from groq import Groq
from typing import Generator

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def build_rag_prompt(query: str, chunks: list[dict]) -> str:
    """
    Build a prompt that grounds the LLM strictly in retrieved context.
    This prevents hallucination — the model can only use what we give it.
    """
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Source {i+1}: {chunk['filename']}, Page {chunk['page']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a precise document assistant. Answer the user's question using ONLY the context provided below.

Rules:
- Base your answer strictly on the provided context
- If the answer isn't in the context, say "I couldn't find that in the provided documents"
- Always mention which source/page your answer comes from
- Be concise and clear
- Do not make up information

Context:
{context}

Question: {query}

Answer:"""


def stream_rag_response(query: str, chunks: list[dict]) -> Generator[str, None, None]:
    """Stream LLM response grounded in retrieved chunks."""
    prompt = build_rag_prompt(query, chunks)

    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        max_tokens=1024,
        temperature=0.2,  # low temp = more factual, less creative
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def generate_summary(chat_history: list[dict], doc_names: list[str]) -> str:
    """Generate a clean summary of the entire chat session."""
    history_text = "\n".join([
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in chat_history
    ])

    docs_list = ", ".join(doc_names)

    prompt = f"""Summarize the following document Q&A session into a clean, structured report.
    
Documents discussed: {docs_list}

Conversation:
{history_text}

Write a structured summary with:
1. Documents analyzed
2. Key questions asked
3. Main findings and answers
4. Important passages or data points mentioned

Keep it professional and concise."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1500,
        temperature=0.3,
    )
    return response.choices[0].message.content
