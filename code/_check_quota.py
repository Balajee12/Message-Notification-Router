"""Check quota across newer models."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import openai
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

candidates = [
    "gpt-4.1-nano", "gpt-4.1-mini", "gpt-4.1",
    "gpt-5-nano", "gpt-5-mini",
    "gpt-3.5-turbo-0125",
]
for model_id in candidates:
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Say ok"}],
            max_tokens=5,
        )
        print(f"WORKS  {model_id}: {resp.choices[0].message.content!r}")
    except openai.RateLimitError as e:
        msg = str(e)[:100]
        print(f"QUOTA  {model_id}: {msg}")
    except openai.NotFoundError:
        print(f"404    {model_id}: not found for this account")
    except Exception as e:
        print(f"ERROR  {model_id}: {type(e).__name__}: {str(e)[:80]}")
