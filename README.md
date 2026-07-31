# SafeX Solutions — FAQ Chatbot

A lightweight FAQ chatbot for the SafeX Solutions website. It answers visitor
questions using local TF-IDF retrieval over a curated FAQ, with an optional free
LLM layer (Groq) that turns the matched answer into natural-sounding prose. No
paid services required, and it works even with no API key set.

## How it works

1. `faq_data.json` — the FAQ knowledge base (question/answer pairs).
2. `retriever.py` — matches the visitor's question to the closest FAQ entries with
   TF-IDF + cosine similarity. Runs entirely locally, no downloads, no API.
3. `app.py` — Flask API. Retrieves candidates, sends them to Groq's free Llama 3.3
   70B model to compose a grounded answer, and falls back to the raw FAQ answer if
   no key is set or the call fails — so the bot always responds.
4. `widget.html` — a drop-in chat widget for the website.

## Run it locally

```bash
pip install -r requirements.txt

# optional: free key (no card) at https://console.groq.com
export GROQ_API_KEY="your_key_here"    # Windows: set GROQ_API_KEY=...

python app.py       # -> http://localhost:5000
```

Test:

```bash
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "do you build websites?"}'
```

## Add it to the site

1. Deploy `app.py` somewhere it can stay running (Render, Railway, or an EC2 free
   tier all work).
2. Set `API_URL` in `widget.html` to the deployed backend URL.
3. Paste the widget's `<style>`, `<div>` and `<script>` blocks into the site before
   `</body>`.

## Files

```
app.py           Flask API (retrieval + optional LLM composition)
retriever.py     local TF-IDF FAQ retriever
faq_data.json    FAQ knowledge base
widget.html      drop-in website chat widget
requirements.txt
```

## Notes

- Groq's free tier is ample for a company FAQ bot; Google's Gemini free tier is a
  drop-in fallback if you outgrow it.
- Retrieval itself never calls an external API, so the bot is free to run
  indefinitely regardless of any LLM provider limits.
- To handle loosely-phrased questions better later, swap TF-IDF for sentence-
  transformer embeddings (still free and local, just a one-time model download).
