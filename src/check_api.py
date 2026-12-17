#!/usr/bin/env python3
"""Validate GEMINI_API_KEY and inspect available Gemini embedding models."""

import os
from pathlib import Path
from dotenv import load_dotenv


TEST_TEXT = "salt and sodium daily intake"

# Priority order for selecting the best available text embedding model
PREFERRED_TEXT_EMBED_MODELS = [
    "models/gemini-embedding-001",
    "models/gemini-embedding-2",
    "models/gemini-embedding-2-preview",
    "models/text-embedding-004",
]


def redact_secret(text: str, secret: str | None) -> str:
    """Ensure the API key never appears in any error output."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def choose_best_model(available_names: list[str]) -> str:
    """Pick the best available text embedding model from API-returned names."""
    for candidate in PREFERRED_TEXT_EMBED_MODELS:
        if candidate in available_names:
            return candidate
    for name in available_names:
        if "gemini-embedding" in name or "text-embedding" in name:
            return name
    return available_names[0]


def main() -> None:
    # 1. Read GEMINI_API_KEY from .env using python-dotenv (never print/log key)
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or not api_key.strip():
        print(f"ERROR: GEMINI_API_KEY is missing or empty in {env_path.name}")
        return
    api_key = api_key.strip()

    try:
        # 2. Check SDK / Gemini API version (prefer google-genai; fallback with flag)
        use_legacy = False
        try:
            from google import genai
        except ImportError:
            use_legacy = True
            import google.generativeai as legacy_genai  # type: ignore[no-redef]
            print(
                "WARNING: 'google-genai' is not available; falling back to legacy "
                f"'google-generativeai' v{getattr(legacy_genai, '__version__', 'unknown')}"
            )

        if not use_legacy:
            client = genai.Client(api_key=api_key)
            http_opts = getattr(getattr(client, "_api_client", None), "_http_options", None)
            api_ver = getattr(http_opts, "api_version", None) or "default (v1beta)"
            print(f"SDK: google-genai v{genai.__version__} | Gemini REST API version: {api_ver}")

            # 3. List available embedding models (print only model names and display names)
            embed_models: list[tuple[str, str]] = []
            for m in client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                name = getattr(m, "name", "") or ""
                display_name = getattr(m, "display_name", "") or ""
                if "embedContent" in actions or (not actions and "embed" in name.lower()):
                    embed_models.append((name, display_name))

            print("Available embedding models (name | display_name):")
            for name, display_name in embed_models:
                print(f"  {name} | {display_name}")

            if not embed_models:
                raise RuntimeError("No embedding models returned by the Gemini API.")

            # 4. Minimal test: embed single string using best available text embedding model
            chosen_model = choose_best_model([name for name, _ in embed_models])
            response = client.models.embed_content(
                model=chosen_model,
                contents=TEST_TEXT,
            )
            if not response.embeddings or not response.embeddings[0].values:
                raise RuntimeError("API returned an empty embedding response.")
            vector = list(response.embeddings[0].values)

        else:
            legacy_genai.configure(api_key=api_key)
            embed_models = []
            for m in legacy_genai.list_models():
                methods = getattr(m, "supported_generation_methods", None) or []
                if "embedContent" in methods:
                    embed_models.append((m.name, getattr(m, "display_name", "")))

            print("Available embedding models (name | display_name):")
            for name, display_name in embed_models:
                print(f"  {name} | {display_name}")

            if not embed_models:
                raise RuntimeError("No embedding models returned by the Gemini API.")

            chosen_model = choose_best_model([name for name, _ in embed_models])
            res = legacy_genai.embed_content(model=chosen_model, content=TEST_TEXT)
            vector = list(res["embedding"])

        print(f"Test model used: {chosen_model}")
        print(f"Embedding dimension: {len(vector)}")
        print(f"First 5 values: {vector[:5]}")

        # 5. Print API_KEY_OK if everything worked
        print("API_KEY_OK")

    except Exception as exc:
        print(f"ERROR: {redact_secret(str(exc), api_key)}")


if __name__ == "__main__":
    main()
