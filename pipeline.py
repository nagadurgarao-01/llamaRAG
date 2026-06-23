import os
from dotenv import load_dotenv
import torch

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, PromptTemplate, Settings
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()
hf_token = os.getenv("HF_HUB_TOKEN")
if not hf_token:
    raise RuntimeError(
        "HF_HUB_TOKEN is not set. Create a .env file from .env.example or set the environment variable."
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_PATH = os.path.join(
    BASE_DIR,
    "DATA",
    "gemini-for-google-workspace-prompting-guide-101.pdf",
)

system_prompt = """<|system|># You are a Q&A assistant. Your goal is to answer the question as accurately as possible based on the instructions and context provided
"""
query_wrapper_prompt = PromptTemplate("<|user|>{query_str}<|assistant|>")

llm = HuggingFaceLLM(
    context_window=4096,
    max_new_tokens=256,
    system_prompt=system_prompt,
    query_wrapper_prompt=query_wrapper_prompt,
    tokenizer_name="mistralai/Mistral-7B-v0.1",
    model_name="mistralai/Mistral-7B-v0.1",
    device_map="auto",
    stopping_ids=[50278, 50279, 50277, 1, 0],
    tokenizer_kwargs={"max_length": 4096},
    model_kwargs={"dtype": torch.bfloat16},
)

embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-mpnet-base-v2",
)


def main():
    doc = SimpleDirectoryReader(input_files=[DOC_PATH]).load_data()
    Settings.chunk_size = 1024
    Settings.llm = llm
    Settings.embed_model = embed_model

    index = VectorStoreIndex.from_documents(doc)
    query_engine = index.as_query_engine()

    response = query_engine.query("what is prompt engineering?")
    print("RESPONSE:", response)


if __name__ == "__main__":
    main()
