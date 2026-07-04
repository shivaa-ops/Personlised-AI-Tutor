import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
MY_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

try:
    if not MY_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Put it in your .env file.")

    genai.configure(api_key=MY_KEY)
    
    # 2. Try to list models
    print("✅ Connection Successful! Here are the models you can use:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            name = m.name.replace("models/", "")
            print(f" - {name}")

except Exception as e:
    print(f"\n❌ Error Details: {e}")
    print("\nPossible fixes:")
    print("1. If it says '403' or 'API key not valid': rotate key and update .env.")
    print("2. If it says 'missing': add GOOGLE_API_KEY in .env.")
    print("3. If it says 'module not found': Run 'pip install google-generativeai python-dotenv'")