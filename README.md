# llamaRAG

Simple local QA pipeline using `llama_index` and Hugging Face models.

## Setup

1. Create a virtual environment and activate it.
2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set your Hugging Face token:
   ```powershell
   copy .env.example .env
   ```
4. Update `.env` with your actual `HF_HUB_TOKEN`.

## Run

```powershell
python pipeline.py
```

## Notes

- `.env` is ignored by `.gitignore`.
- The `DATA/` folder is included in the repository but should not contain secrets.
- `pipeline.py` now uses a portable path for the PDF and validates the token at runtime.
