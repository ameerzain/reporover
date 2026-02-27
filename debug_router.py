
from dotenv import load_dotenv
from src.graph import router_node

load_dotenv()

questions = [
    "What is the main entry point?",
    "How does the authentication work?",
    "What is a function in Python?",
    "Where is the database config?",
]

print("[DEBUG] Debugging Router Logic...\n")

for q in questions:
    state = {"question": q}
    print(f"--- Question: '{q}' ---")
    try:
        result = router_node(state)
        print(f"Result: {result}\n")
    except Exception as e:
        print(f"Error: {e}\n")
