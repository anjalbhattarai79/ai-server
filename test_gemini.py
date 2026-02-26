import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

print(f"API Key present: {bool(api_key)}")

models_to_test = ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-exp", "gemini-2.5-flash"]

for model in models_to_test:
    print(f"\nTesting model: {model}")
    try:
        llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key)
        response = llm.invoke("Hi")
        print(f"Success! Response: {response.content}")
        break
    except Exception as e:
        print(f"Failed: {e}")
