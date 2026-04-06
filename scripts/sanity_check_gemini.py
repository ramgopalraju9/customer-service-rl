import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.getcwd())

from google import genai
from src.core.constants import gemini_api_key, llm_model

def test_gemini():
    print(f"Testing Gemini API...")
    print(f"Model: {llm_model}")
    print(f"Key starts with: {gemini_api_key[:8]}...")

    client = genai.Client(api_key=gemini_api_key)
    
    try:
        response = client.models.generate_content(
            model=llm_model,
            contents="Say 'Hello, I am working!' in JSON format: {'message': '...'}",
        )
        print("\n--- RESPONSE START ---")
        print(response.text)
        print("--- RESPONSE END ---\n")
        print("Verification: SUCCESS! Gemini is calling correctly.")
    except Exception as e:
        print("\n--- ERROR START ---")
        print(f"Type: {type(e).__name__}")
        print(f"Message: {str(e)}")
        print("--- ERROR END ---\n")
        print("Verification: FAILED. Check the error message above.")

if __name__ == "__main__":
    test_gemini()
