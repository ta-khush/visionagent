import os
from dotenv import load_dotenv

# Walk up to find .env in the project root
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-5.2"  # The model we're targeting

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set. Add it to .env or export it.")
