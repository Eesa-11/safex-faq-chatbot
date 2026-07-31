"""
FAQ chatbot backend for safexsolutions.com.

Flow per request:
  1. Retrieve top matching FAQ candidates locally (TF-IDF, free, no API).
  2. Send those candidates + the user's question to Groq's free LLM API,
     which composes a natural-sounding answer grounded ONLY in those
     candidates.
  3. If Groq is unreachable or no API key is set, fall back to returning
     the best-matching FAQ answer directly (still fully functional, just
     less conversational).

Setup:
  1. Get a free Groq API key at https://console.groq.com (no card needed).
  2. export GROQ_API_KEY="your_key_here"
  3. pip install flask scikit-learn requests --break-system-packages
  4. python app.py
"""

import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from retriever import FAQRetriever

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

app = Flask(__name__)
CORS(app)  # allow the widget on safexsolutions.com to call this API

retriever = FAQRetriever("faq_data.json")

FALLBACK_MESSAGE = (
    "I'm not totally sure about that one. You can reach the SafeX Solutions "
    "team directly at contact@safexsolutions.com or +92 327 5781580."
)


def compose_with_groq(user_question: str, candidates: list) -> str:
    """Ask Groq's free LLM to write a natural answer grounded in candidates."""
    context = "\n\n".join(
        f"Q: {c['question']}\nA: {c['answer']}" for c in candidates
    )

    system_prompt = (
        "You are the FAQ assistant for SafeX Solutions, a tech/cybersecurity/"
        "marketing company. Answer the user's question in 1-3 friendly, "
        "concise sentences, using ONLY the information in the FAQ context "
        "below. Do not invent facts, prices, or promises that aren't in the "
        "context. If the context doesn't actually answer the question, say "
        "you're not sure and suggest contacting contact@safexsolutions.com "
        "or +92 327 5781580."
    )

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"FAQ context:\n{context}\n\nUser question: {user_question}",
            },
        ],
        "temperature": 0.3,
        "max_tokens": 200,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    user_question = (data.get("message") or "").strip()

    if not user_question:
        return jsonify({"answer": "Ask me anything about SafeX Solutions!"})

    candidates = retriever.retrieve(user_question, top_k=3)

    if not candidates:
        return jsonify({"answer": FALLBACK_MESSAGE, "matched": []})

    if GROQ_API_KEY:
        try:
            answer = compose_with_groq(user_question, candidates)
            return jsonify(
                {"answer": answer, "matched": [c["question"] for c in candidates]}
            )
        except Exception as e:
            app.logger.warning(f"Groq call failed, falling back: {e}")

    # Fallback: no API key set, or Groq call failed -> return best raw match
    best = max(candidates, key=lambda c: c["score"])
    return jsonify({"answer": best["answer"], "matched": [best["question"]]})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "llm_enabled": bool(GROQ_API_KEY)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
