import requests

def generate_answer(query, top_chunks):
    context = ""

    for i, chunk in enumerate(top_chunks):
        context += f"[Chunk {i+1}] (Doc: {chunk['document']}, Page: {chunk['page']})\n"
        context += chunk["content"] + "\n\n"

    prompt = f"""You are a helpful assistant. Answer the question based on the provided context.
Use the context to synthesize a clear, accurate answer. You may combine information from multiple chunks.
Answer using phrases directly from the context where possible.
Avoid unnecessary rephrasing.
Be concise.

If the context does not contain any relevant information to answer the question, reply with:
"Insufficient information in knowledge base."

Context:
{context}

Question: {query}
Answer:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()
        data = response.json()
        if "response" not in data:
            print(f"[Generator] Unexpected API response: {data}")
            return "Error: Unexpected response from LLM."
        return data["response"]
    except requests.exceptions.Timeout:
        print("[Generator] Request timed out.")
        return "Error: LLM request timed out."
    except requests.exceptions.ConnectionError:
        print("[Generator] Could not connect to Ollama. Is it running?")
        return "Error: Could not connect to Ollama."
    except Exception as e:
        print(f"[Generator] Error: {e}")
        return f"Error: {e}"