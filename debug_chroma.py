import os
import chromadb

DB_PATH = "/app/chroma_db"

print(f"🔍 Inspecting ChromaDB at {DB_PATH} ...")

if not os.path.exists(DB_PATH):
    print(f"❌ DB path {DB_PATH} does not exist inside container.")
    exit(1)

try:
    client = chromadb.PersistentClient(path=DB_PATH)
    collections = client.list_collections()
    
    print(f"✅ Connection successful. Found {len(collections)} collections.")
    
    for col in collections:
        count = col.count()
        print(f" 📂 Collection: '{col.name}' | Documents: {count}")
        
        # Peek at one document to see metadata
        if count > 0:
            peek = col.peek(limit=1)
            print(f"    - Sample metadata: {peek['metadatas'][0]}")

except Exception as e:
    print(f"❌ Error inspecting DB: {e}")
