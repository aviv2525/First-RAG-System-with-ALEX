import os
import time
import faiss
import numpy as np
import nltk
import pdfplumber

from google import genai
from google.genai import types
from huggingface_hub import InferenceClient
from nltk.tokenize import sent_tokenize

GEMINI_API_KEY = "AIzaSyCvO5IwSBL_ZoN9Cw-QfBRGv3aLLPACcuo"
HF_TOKEN = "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"
HF_EMBEDDING_MODEL = "ibm-granite/granite-embedding-97m-multilingual-r2"
GEMINI_MODEL = "gemini-2.5-flash"
TOP_K = 3
BATCH_SIZE = 1
DATA_FOLDER = "data"


class RAGEngine:
    def __init__(self):
        self.chunks = []
        self.index = None
        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        self.hf_client = InferenceClient(provider="hf-inference", api_key=HF_TOKEN)
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

    def initialize(self, folder=DATA_FOLDER):
        self.chunks = self._load_documents(folder)
        embeddings = self._embed_texts(self.chunks)
        self.index = self._create_index(embeddings)

    def _load_documents(self, folder):
        if not os.path.exists(folder):
            os.makedirs(folder)
            return []

        chunks = []
        for file_name in os.listdir(folder):
            file_path = os.path.join(folder, file_name)
            if file_name.endswith(".txt"):
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
            elif file_name.endswith(".pdf"):
                text = self._extract_pdf_text(file_path)
            else:
                continue

            for sentence in sent_tokenize(text):
                sentence = sentence.strip()
                if sentence:
                    chunks.append(sentence)

        return chunks

    def _extract_pdf_text(self, file_path):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    def _normalize_embedding(self, raw_output, expected_count):
        arr = np.array(raw_output, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 2:
            if arr.shape[0] != expected_count and expected_count == 1:
                arr = arr.mean(axis=0, keepdims=True)
        elif arr.ndim == 3:
            arr = arr.mean(axis=1)
        return arr.astype("float32")

    def _embed_with_retries(self, inputs, expected_count, max_retries=5):
        for attempt in range(1, max_retries + 1):
            try:
                result = self.hf_client.feature_extraction(inputs, model=HF_EMBEDDING_MODEL)
                return self._normalize_embedding(result, expected_count)
            except Exception as e:
                if attempt == max_retries:
                    raise
                time.sleep(attempt * 3)

    def _embed_texts(self, texts, batch_size=BATCH_SIZE):
        all_embeddings = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            embeddings = self._embed_with_retries(batch, len(batch))
            all_embeddings.append(embeddings)
        return np.vstack(all_embeddings).astype("float32")

    def _create_index(self, embeddings):
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def _retrieve(self, query, k=TOP_K):
        query_emb = self._embed_with_retries(query, 1)
        faiss.normalize_L2(query_emb)
        scores, indexes = self.index.search(query_emb, k)
        return [self.chunks[idx] for idx in indexes[0] if idx != -1]

    def answer(self, question):
        chunks = self._retrieve(question)
        context = "\n".join(chunks)

        prompt = f"""You are a helpful RAG assistant.

Use the provided context to answer the user's question.

Rules:
1. First answer using only the provided context.
2. If the context does not contain enough information, say:
   "I do not have enough information in the documents, but based on general knowledge..."
3. Keep the answer simple and clear.
4. Do not invent facts from the documents.

Context:
{context}

Question:
{question}

Answer:"""

        response = self.gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=500,
                thinking_config=types.ThinkingConfig(thinking_budget=0)
            )
        )

        return {
            "answer": response.text.strip(),
            "sources": chunks
        }

    def get_document_list(self, folder=DATA_FOLDER):
        if not os.path.exists(folder):
            return []
        return [f for f in os.listdir(folder) if f.endswith((".txt", ".pdf"))]
