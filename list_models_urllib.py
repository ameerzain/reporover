import os
import urllib.request
import json

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("❌ GEMINI_API_KEY environment variable not found.")
    exit(1)

url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"

print(f"🔍 Querying Gemini API for models...")
print("-" * 60)

try:
    with urllib.request.urlopen(url) as response:
        data = json.loads(response.read().decode())
        
    models = data.get('models', [])
    print(f"✅ Found {len(models)} models accessible with your API key:")
    print("-" * 60)

    for m in models:
        name = m.get('name')
        methods = m.get('supportedGenerationMethods', [])
        
        if 'embedContent' in methods:
            print(f"✅ EMBEDDING MODEL: {name}")
        elif 'generateContent' in methods:
            print(f"ℹ️  GENERATION MODEL: {name}")
        else:
            print(f"   Model: {name}")
            
        print(f"   Methods: {methods}")
        print("-" * 60)

except Exception as e:
    print(f"❌ Error querying API: {e}")
