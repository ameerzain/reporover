import os
import google.generativeai as genai

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("❌ GEMINI_API_KEY environment variable not found.")
    exit(1)

genai.configure(api_key=api_key)

print(f"🔍 Listing available Gemini models for your API key...")
print("-" * 60)

try:
    for m in genai.list_models():
        if 'embedContent' in m.supported_generation_methods:
            print(f"✅ EMBEDDING MODEL: {m.name}")
        elif 'generateContent' in m.supported_generation_methods:
            print(f"ℹ️  GENERATION MODEL: {m.name}")
        else:
            print(f"   Model: {m.name}")
            
        print(f"   Methods: {m.supported_generation_methods}")
        print("-" * 60)
except Exception as e:
    print(f"❌ Error listing models: {e}")
