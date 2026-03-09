import fitz 
import os
import re
from transformers import AutoTokenizer



def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_number in range(len(doc)):
        page = doc.load_page(page_number)
        text = page.get_text("text")
        pages.append({
            "page_number": page_number + 1,
            "text": text
        })

    return pages


def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

def chunk_text(text, chunk_size=500, overlap=150):
    tokens = tokenizer.encode(text)
    chunks = []

    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)

        chunks.append(chunk_text)
        start += chunk_size - overlap

    return chunks

def process_all_pdfs(raw_folder="data/raw"):
    all_chunks = []

    for file in os.listdir(raw_folder):
        if file.endswith(".pdf"):
            path = os.path.join(raw_folder, file)
            pages = extract_text_from_pdf(path)

            for page in pages:
                cleaned = clean_text(page["text"])
                chunks = chunk_text(cleaned)

                for chunk in chunks:
                    all_chunks.append({
                        "document": file,
                        "page": page["page_number"],
                        "content": chunk
                    })

    return all_chunks