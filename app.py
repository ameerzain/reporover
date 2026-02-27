"""
Repo-Rover — Chainlit Chat Interface.

This is the main entry point for the application.
Run with: chainlit run app.py -w
"""

import re
import chainlit as cl
from src.ingest import ingest_repo
from src.graph import build_graph


WELCOME_MESSAGE = """
# 🚀 Repo-Rover

**Chat with any GitHub repository using AI.**

To get started, paste a **GitHub repository URL** below.
For example: `https://github.com/expressjs/express`

I'll clone it, analyze the code, and then you can ask me anything about it!
"""

GITHUB_URL_PATTERN = re.compile(
    r"https?://github\.com/[\w\-\.]+/[\w\-\.]+/?.*"
)


@cl.on_chat_start
async def on_chat_start():
    """Initialize session and send welcome message."""
    cl.user_session.set("repo_ingested", False)
    cl.user_session.set("collection_name", "")
    cl.user_session.set("repo_path", "")

    await cl.Message(content=WELCOME_MESSAGE).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages — either repo URL or question."""
    user_input = message.content.strip()
    repo_ingested = cl.user_session.get("repo_ingested", False)

    if not repo_ingested:
        await _handle_repo_url(user_input)
    else:
        await _handle_question(user_input)


async def _handle_repo_url(url: str):
    """Process a GitHub URL: clone and ingest the repository."""
    if not GITHUB_URL_PATTERN.match(url):
        await cl.Message(
            content="❌ That doesn't look like a valid GitHub URL.\n\n"
                    "Please paste a URL like: `https://github.com/owner/repo`"
        ).send()
        return

    # Start ingestion with progress steps
    msg = cl.Message(content="")
    await msg.send()

    async with cl.Step(name="🔍 Cloning Repository", type="tool") as step:
        step.output = f"Cloning `{url}` ..."

    try:
        # Run ingestion (blocking, but informative)
        async with cl.Step(name="📦 Ingesting Code", type="tool") as step:
            step.output = "Parsing files, chunking code, and creating embeddings...\nThis may take a few minutes for large repos."

            # Run the sync ingestion in a thread
            repo_path, collection_name = await cl.make_async(ingest_repo)(url)

        # Store in session
        cl.user_session.set("repo_ingested", True)
        cl.user_session.set("collection_name", collection_name)
        cl.user_session.set("repo_path", repo_path)

        msg.content = (
            f"✅ **Repository ingested successfully!**\n\n"
            f"📁 **Repo:** `{url}`\n"
            f"🗄️ **Collection:** `{collection_name}`\n\n"
            f"You can now ask me anything about this codebase. Try:\n"
            f"- *\"What is the main entry point?\"*\n"
            f"- *\"How does the routing work?\"*\n"
            f"- *\"Explain the project architecture\"*\n"
            f"- *\"What dependencies does this project use?\"*"
        )
        await msg.update()

    except Exception as e:
        msg.content = f"❌ **Ingestion failed:**\n```\n{str(e)}\n```\nPlease check the URL and try again."
        await msg.update()


async def _handle_question(question: str):
    """Process a question about the ingested repository with live updates."""
    collection_name = cl.user_session.get("collection_name", "")
    repo_path = cl.user_session.get("repo_path", "")

    if not collection_name:
        await cl.Message(
            content="⚠️ No repository loaded. Please paste a GitHub URL first."
        ).send()
        return

    # Build the graph
    graph = build_graph(collection_name, repo_path)

    # Initial state
    inputs = {
        "question": question,
        "generation": "",
        "documents": [],
        "collection_name": collection_name,
        "retry_count": 0,
        "route": "",
        "file_to_read": "",
        "repo_path": repo_path,
        "rewritten_query": "",
    }

    # Configuration for LangGraph (optional session tracking)
    config = {"configurable": {"thread_id": cl.user_session.get("id")}}
    
    final_answer = ""
    current_step = None

    try:
        async with cl.Step(name="Thinking", type="run") as root_step:
            root_step.input = question
            
            async for event in graph.astream_events(inputs, config=config, version="v2"):
                kind = event["event"]
                name = event["name"]
                data = event["data"]

                # Map internal node names to user-friendly valid step names
                node_map = {
                    "router": "🧠 Routing Query",
                    "retriever": "🔍 Searching Codebase",
                    "grader": "⚖️ Evaluating Relevance",
                    "navigator": "🔗 Resolving Imports",
                    "generator": "📝 Generating Answer",
                    "direct_read": "📖 Reading File",
                }
                
                if kind == "on_chain_start" and name in node_map:
                    current_step = cl.Step(name=node_map[name], type="tool", parent_id=root_step.id)
                    await current_step.send()
                
                elif kind == "on_chain_end" and name in node_map:
                    if current_step:
                        # Capture specific outputs for intermediate feedback
                        output = data.get("output", {})
                        
                        if name == "router":
                            route = output.get("route", "unknown")
                            current_step.output = f"Selected strategy: **{route}**"
                        
                        elif name == "retriever":
                            docs = output.get("documents", [])
                            current_step.output = f"Found {len(docs)} relevant code chunks."
                            
                        elif name == "grader":
                            route = output.get("route", "unknown")
                            if route == "retry":
                                current_step.output = f"Relevance low. Retrying retrieval..."
                            else:
                                docs = output.get("documents", [])
                                current_step.output = f"Kept {len(docs)} highly relevant documents."
                                
                        elif name == "generator":
                            final_answer = output.get("generation", "")
                            current_step.output = "Answer generated successfully."
                        
                        elif name == "direct_read":
                             docs = output.get("documents", [])
                             if docs:
                                 current_step.output = f"Read content of {docs[0].metadata.get('source')}"
                             else:
                                 current_step.output = "File not found or empty."

                        await current_step.update()
                        current_step = None
            
            root_step.output = "Finished processing."

        if final_answer:
            await cl.Message(content=final_answer).send()
        else:
            await cl.Message(content="❌ I couldn't generate an answer. Please check logs.").send()

    except Exception as e:
        if current_step:
            current_step.output = f"Error: {str(e)}"
            await current_step.end()
        await cl.Message(content=f"❌ **Error processing request:**\n```\n{str(e)}\n```").send()
