"""Test with new google-genai SDK and extract quota detail."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

key = os.getenv("GEMINI_API_KEY", "")
print(f"Key length: {len(key)}")

try:
    from google import genai
    from google.genai import types
    print("Using NEW google-genai SDK")
    client = genai.Client(api_key=key)
    # List models
    print("\nListing models...")
    models = list(client.models.list())
    flash_models = [m.name for m in models if "flash" in m.name.lower() or "pro" in m.name.lower()]
    print(f"Found {len(models)} models, flash/pro: {flash_models[:10]}")
except ImportError:
    print("google-genai not installed")

# Try a simple call with each model
candidates = [
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-1.5-flash-8b-latest",
    "gemini-1.5-flash-latest",
]
print("\nTesting models...")
for model_id in candidates:
    try:
        resp = client.models.generate_content(
            model=model_id,
            contents='Return only: {"ok":true}',
            config=types.GenerateContentConfig(
                max_output_tokens=20,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        print(f"  WORKS  {model_id}: {resp.text.strip()[:60]}")
        break
    except Exception as e:
        msg = str(e)
        if "quota" in msg.lower() or "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            # Check if it's per-minute or per-day
            if "PerDay" in msg or "per_day" in msg.lower():
                print(f"  DAILY_QUOTA  {model_id}")
            else:
                print(f"  RPM_QUOTA    {model_id} (retry in ~60s)")
        elif "not found" in msg.lower() or "404" in msg or "NOT_FOUND" in msg:
            print(f"  404    {model_id}")
        else:
            print(f"  ERROR  {model_id}: {msg[:120]}")
