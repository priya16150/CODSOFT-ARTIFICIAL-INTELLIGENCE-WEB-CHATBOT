import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
print(f"Your key starts with: {api_key[:15]}...")

genai.configure(api_key=api_key)

print("\n✅ Available models (that support generateContent):")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(f"  - {m.name}")