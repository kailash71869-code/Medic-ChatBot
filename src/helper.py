import os
from typing import Any, cast

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


def load_pdf_file(data: str):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=cast(Any, PyPDFLoader))
    documents = loader.load()
    return documents


def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20
    )

    text_chunks = text_splitter.split_documents(extracted_data)

    return text_chunks


def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def load_hugging_face_llm(
    model_id: str = "google/flan-t5-base",
    temperature: float = 0.0,
    max_new_tokens: int = 220,
):
    """Load a local Hugging Face Seq2Seq model tuned for detailed medical answers."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    gen_pipeline = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        min_new_tokens=40,
        max_new_tokens=max_new_tokens,
        truncation=True,
        max_length=512,
        num_beams=1,
        no_repeat_ngram_size=3,
        repetition_penalty=1.25,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
    )
    return HuggingFacePipeline(pipeline=gen_pipeline)


def load_llm(temperature: float = 0.3, max_new_tokens: int = 500):
    """Use Gemini if GEMINI_API_KEY/GOOGLE_API_KEY is set, otherwise local HuggingFace."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip().strip('"').strip("'")
    if api_key:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_new_tokens,
        )
    return load_hugging_face_llm(temperature=0.0, max_new_tokens=220)

