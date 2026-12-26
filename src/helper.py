import os
from typing import Any, List, Optional, cast

import torch
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import PrivateAttr
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


class LocalSeq2SeqLLM(LLM):
    """Version-safe LangChain wrapper around Hugging Face Seq2Seq models.

    Uses model.generate() directly instead of pipeline('text2text-generation'),
    which was removed in transformers 5.x.
    """

    model_id: str = "google/flan-t5-base"
    max_input_tokens: int = 512
    max_new_tokens: int = 220
    temperature: float = 0.0
    repetition_penalty: float = 1.25
    no_repeat_ngram_size: int = 3

    _tokenizer: Any = PrivateAttr(default=None)
    _model: Any = PrivateAttr(default=None)
    _device: str = PrivateAttr(default="cpu")

    def __init__(self, **data: Any):
        super().__init__(**data)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        self._model.to(device)
        self._model.eval()

    @property
    def _llm_type(self) -> str:
        return "local-seq2seq"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(kwargs.get("max_new_tokens", self.max_new_tokens)),
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "repetition_penalty": self.repetition_penalty,
            # Greedy decoding is ~2-3x faster on CPU while keeping clean non-repetitive text.
            "num_beams": 1,
        }
        if self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        text = self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        if stop:
            for token in stop:
                if token in text:
                    text = text.split(token)[0].strip()
        return text


def load_pdf_file(data: str):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=cast(Any, PyPDFLoader))
    return loader.load()


def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return text_splitter.split_documents(extracted_data)


def download_hugging_face_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_gemini_api_key() -> str:
    return (
        (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
        .strip()
        .strip('"')
        .strip("'")
    )


def get_active_model_info() -> dict[str, str]:
    if get_gemini_api_key():
        return {
            "provider": "Google Gemini",
            "model": "gemini-2.5-flash",
            "label": "Gemini 2.5 Flash",
        }
    return {
        "provider": "Local",
        "model": "google/flan-t5-base",
        "label": "Flan-T5",
    }


def load_hugging_face_llm(
    model_id: str = "google/flan-t5-base",
    temperature: float = 0.0,
    max_new_tokens: int = 220,
):
    """Load a local Hugging Face Seq2Seq model tuned for medical Q&A."""
    return LocalSeq2SeqLLM(
        model_id=model_id,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )


def load_llm(temperature: float = 0.3, max_new_tokens: int = 500):
    """Use Gemini if GEMINI_API_KEY/GOOGLE_API_KEY is set, otherwise local Flan-T5."""
    api_key = get_gemini_api_key()
    if api_key:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_new_tokens,
        )
    return load_hugging_face_llm(temperature=0.0, max_new_tokens=160)
