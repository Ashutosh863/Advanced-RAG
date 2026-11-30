import re
import time
import numpy as np
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# Document Loader + Chunking
def load_and_split(pdf_path: str) -> List[Document]:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_documents(documents)

# Embedding Model
def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# Vector Store
def build_vector_store(docs, embeddings):
    return FAISS.from_documents(docs, embeddings)

# BM25 Retriever
def tokenize(text):
    # lowercase and drop punctuation so "RCA?" matches "rca"
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.corpus = [tokenize(doc.page_content) for doc in docs]
        self.bm25 = BM25Okapi(self.corpus)

    def retrieve(self, query, top_k=5):
        scores = self.bm25.get_scores(tokenize(query))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.docs[i] for i in top_indices]

# Hybrid Retriever
class HybridRetriever:
    def __init__(self, vectorstore, bm25, rrf_k=60):
        self.vectorstore = vectorstore
        self.bm25 = bm25
        self.rrf_k = rrf_k

    def retrieve(self, query, top_k=5):
        vector_docs = self.vectorstore.similarity_search(query, k=top_k)
        bm25_docs = self.bm25.retrieve(query, top_k)

        # Reciprocal Rank Fusion: a chunk scores higher the better it ranks
        # in each list, and chunks found by both retrievers add up
        scores, docs = {}, {}
        for ranked in (vector_docs, bm25_docs):
            for rank, doc in enumerate(ranked, start=1):
                key = doc.page_content
                docs[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        best = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [docs[key] for key in best]


# LLM Generator (Local HF Model)

MODEL_NAME = "google/flan-t5-base"

# FLAN-T5 is a sequence-to-sequence model, so it needs the Seq2SeqLM class
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def generate_answer(query, context_docs):
    context = "\n\n".join([doc.page_content for doc in context_docs])

    # The question goes first: input over 512 tokens is cut from the end,
    # which then drops the lowest ranked context instead of the question
    prompt = (
        "Answer the question based only on the context below.\n"
        f"Question: {query}\n"
        f"Context:\n{context}\n"
        "Answer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)
