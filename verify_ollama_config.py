
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

# Load environment variables
load_dotenv()

# Get configuration
ollama_base_url = os.getenv("OLLAMA_BASE_URL")
ollama_model = os.getenv("OLLAMA_MODEL")

print(f"Testing Ollama connection...")
print(f"URL: {ollama_base_url}")
print(f"Model: {ollama_model}")

try:
    llm = ChatOllama(
        base_url=ollama_base_url,
        model=ollama_model,
        temperature=0
    )
    
    print("\nSending request to Ollama...")
    response = llm.invoke("Hello, are you working?")
    print(f"\nResponse received:\n{response.content}")
    print("\n[SUCCESS] Ollama configuration is working correctly!")
    
except Exception as e:
    print(f"\n[ERROR] Error connecting to Ollama: {e}")
