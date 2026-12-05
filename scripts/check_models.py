"""List the models each API key can use, so you can fill config/models.yaml."""
import os

import httpx
from dotenv import load_dotenv

load_dotenv()


def list_openai_style(name, url, key_env, prefix_filter=None):
    key = os.getenv(key_env)
    if not key:
        print(f"{name}: {key_env} missing in .env")
        return
    try:
        r = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=20)
        r.raise_for_status()
    except httpx.HTTPError as e:
        print(f"{name}: request failed ({e})")
        return
    ids = sorted(m["id"] for m in r.json()["data"])
    if prefix_filter:
        ids = [i for i in ids if i.startswith(prefix_filter)]
    print(f"\n{name} ({len(ids)} models)")
    for i in ids:
        print("  ", i)


def list_gemini():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("Gemini: GEMINI_API_KEY missing in .env")
        return
    try:
        r = httpx.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": key},
            timeout=20,
        )
        r.raise_for_status()
    except httpx.HTTPError as e:
        print(f"Gemini: request failed ({e})")
        return
    print("\nGemini (text models)")
    for m in r.json()["models"]:
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print("  ", m["name"].removeprefix("models/"))


def check_tavily():
    key = os.getenv("TAVILY_API_KEY")
    print("\nTavily:", "key found" if key else "TAVILY_API_KEY missing in .env")


if __name__ == "__main__":
    list_openai_style("OpenAI", "https://api.openai.com/v1/models", "OPENAI_API_KEY", "gpt")
    list_openai_style("Groq", "https://api.groq.com/openai/v1/models", "GROQ_API_KEY")
    list_gemini()
    check_tavily()
