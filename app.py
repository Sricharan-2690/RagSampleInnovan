"""
STREAMLIT AGENTIC RAG APPLICATION (app.py)
------------------------------------------
A rich, modern web interface supporting:
1. PDF Upload & Ingestion: Parses via Docling, chunks, embeds, and stores in Qdrant.
2. Collection Selection: Switch between multiple indexed Qdrant collections.
3. Interactive Agentic Chat: Agent decides when to search Qdrant, calculate, or web search.
4. Tool Execution Trace: Expandable UI blocks showing agent reasoning and tool outputs.
"""

import streamlit as st
from pathlib import Path
import sys

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentic_rag.config import list_qdrant_collections, QDRANT_HOST, QDRANT_PORT
from agentic_rag.tools import set_active_collection, get_active_collection
from agentic_rag.ingest_adapter import ingest_uploaded_pdf
from agentic_rag.executor import get_agent_runner, describe_agent_error
from agentic_rag import chat_store

# Page configuration
st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .status-badge {
        background-color: #E2E8F0;
        color: #0F172A;
        padding: 0.3rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .tool-box {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 0.8rem;
        border-radius: 4px;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def start_docling_preload():
    """Loads the docling models in a background thread, once per server
    process, so the first upload doesn't wait ~20-30 s for them. An upload
    started before it finishes simply waits for the same load (no double load)."""
    import threading
    from parse import preload_models  # Parsing-main is on sys.path (ingest_adapter)
    thread = threading.Thread(target=preload_models, name="docling-preload", daemon=True)
    thread.start()
    return thread


def init_session_state():
    """Initializes Streamlit session state variables."""
    # None = a fresh, not-yet-saved chat (it's written to SQLite on the first message)
    if "current_chat_id" not in st.session_state:
        st.session_state.current_chat_id = None
    if "selected_collection" not in st.session_state:
        st.session_state.selected_collection = None


def open_chat(chat_id):
    """Switches the UI to a stored chat (or a new one when chat_id is None)."""
    st.session_state.current_chat_id = chat_id
    if chat_id:
        chat = chat_store.get_chat(chat_id)
        if chat and chat.get("collection"):
            st.session_state.selected_collection = chat["collection"]


def render_chat_list():
    """New chat button + list of saved chats (click to resume, 🗑 to delete)."""
    if st.sidebar.button("➕ New chat", use_container_width=True, type="primary"):
        open_chat(None)
        st.rerun()

    chats = chat_store.list_chats(limit=50)
    if not chats:
        st.sidebar.caption("No saved chats yet. Ask a question to start one.")
        return

    st.sidebar.caption("Recent chats")
    for chat in chats:
        is_current = chat["id"] == st.session_state.current_chat_id
        col_open, col_del = st.sidebar.columns([5, 1])
        label = ("▶ " if is_current else "") + chat["title"]
        if col_open.button(label, key=f"open_{chat['id']}", use_container_width=True,
                           help=f"Collection: {chat.get('collection') or '-'}"):
            open_chat(chat["id"])
            st.rerun()
        if col_del.button("🗑", key=f"del_{chat['id']}", help="Delete this chat"):
            chat_store.delete_chat(chat["id"])
            if is_current:
                open_chat(None)
            st.rerun()


def render_sidebar():
    """Renders the Streamlit sidebar: chats, PDF upload & collection management."""
    st.sidebar.title("💬 Chats")
    render_chat_list()
    st.sidebar.markdown("---")

    st.sidebar.title(" Knowledge Base")

    # Qdrant Status Badge
    st.sidebar.markdown(f"**Qdrant Vector DB:** <a href='http://{QDRANT_HOST}:{QDRANT_PORT}/dashboard' target='_blank'>{QDRANT_HOST}:{QDRANT_PORT}</a>", unsafe_allow_html=True)
    st.sidebar.markdown("---")

    # Step 1: PDF Upload Section
    st.sidebar.subheader("1. Upload New PDF Document")
    if start_docling_preload().is_alive():
        st.sidebar.caption("⏳ Loading parsing models in the background…")
    else:
        st.sidebar.caption("✅ Parsing models loaded")
    uploaded_file = st.sidebar.file_uploader(
        "Upload a PDF to parse and index into Qdrant",
        type=["pdf"],
        help="Triggers Docling parsing, VLM image descriptions, 512 hybrid chunking & Qdrant embedding."
    )

    if uploaded_file is not None:
        if st.sidebar.button("Process & Index PDF", use_container_width=True):
            # Overall progress: parsing dominates the time (incl. VLM captions).
            stage_spans = {"parse": (0.0, 0.85), "chunk": (0.85, 0.90), "store": (0.90, 1.0)}
            stage_names = {"parse": "Parsing", "chunk": "Chunking", "store": "Embedding & storing"}
            progress_bar = st.sidebar.progress(0.0, text="Starting ingestion...")

            def on_progress(stage: str, fraction: float, message: str):
                lo, hi = stage_spans[stage]
                progress_bar.progress(min(lo + (hi - lo) * fraction, 1.0),
                                      text=f"{stage_names[stage]}: {message}")

            with st.spinner(f"Parsing & indexing '{uploaded_file.name}' in page batches "
                            f"(progress is saved; re-upload the same file to resume if interrupted)..."):
                try:
                    new_col = ingest_uploaded_pdf(uploaded_file, progress_callback=on_progress)
                    select_collection(new_col)
                    st.sidebar.success(f"✅ Successfully indexed into collection: **{new_col}**")
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"❌ Ingestion failed: {str(e)}")

    st.sidebar.markdown("---")

    # Step 2: Collection Selector
    st.sidebar.subheader("2. Active Collection")
    collections = list_qdrant_collections()

    if collections:
        if st.session_state.selected_collection not in collections:
            select_collection(collections[0])
        default_index = collections.index(st.session_state.selected_collection)

        chosen_col = st.sidebar.selectbox(
            "Select Document Collection",
            options=collections,
            index=default_index,
            help="Choose which document collection the agent should query in this chat."
        )

        if chosen_col != st.session_state.selected_collection:
            select_collection(chosen_col)

        st.sidebar.info(f"Target Collection: **{chosen_col}**")
    else:
        st.sidebar.warning("No collections found in Qdrant. Please upload a PDF above to create one.")


def select_collection(collection):
    """Sets the collection for this browser session and saves it on the current chat."""
    st.session_state.selected_collection = collection
    set_active_collection(collection)
    if st.session_state.current_chat_id:
        chat_store.update_chat_collection(st.session_state.current_chat_id, collection)


def render_tool_trace(tool_trace, key_prefix, expanded=False):
    if not tool_trace:
        return
    with st.expander("🛠️ Agent Tool Execution Trace", expanded=expanded):
        for i, step in enumerate(tool_trace):
            st.markdown(f"**Tool Invoked:** `{step.get('tool', 'Tool')}`")
            st.markdown(f"**Input:** `{step.get('input', '')}`")
            st.text_area("Tool Output", value=str(step.get("output", "")), height=140,
                         disabled=True, key=f"trace_{key_prefix}_{i}")


def render_main():
    """Renders the main Chat Interface."""
    st.markdown("<div class='main-header'> Agentic RAG Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Hybrid Vector Search (Qdrant + BM25 + Cross-Encoder) powered by LangChain Agent & Groq</div>", unsafe_allow_html=True)

    active_col = st.session_state.selected_collection or get_active_collection()
    if active_col:
        st.info(f"🔍 Currently querying Qdrant collection: **{active_col}**")
    else:
        st.warning("⚠️ No active collection selected. Please upload a PDF in the sidebar or start Qdrant.")

    chat_id = st.session_state.current_chat_id
    history = chat_store.get_messages(chat_id) if chat_id else []

    # Render stored chat history
    for n, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_tool_trace(msg.get("tool_trace"), key_prefix=f"m{n}")

    # Chat Input Box
    if prompt := st.chat_input("Ask a question about the document, request calculations, or ask for internet info..."):
        # First message of a new chat: create it in the DB, titled by the question
        if not chat_id:
            chat_id = chat_store.create_chat(collection=active_col, title=chat_store.make_title(prompt))
            st.session_state.current_chat_id = chat_id

        chat_store.add_message(chat_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Assistant Response (agent sees this chat's earlier turns)
        with st.chat_message("assistant"):
            with st.spinner("Agent is reasoning and executing tools..."):
                try:
                    runner = get_agent_runner()
                    result = runner.run(user_input=prompt, chat_history=history, collection=active_col,
                                        trace_metadata={"chat_id": chat_id})

                    answer = result.get("output", "")
                    tool_trace = result.get("tool_trace", [])

                    render_tool_trace(tool_trace, key_prefix="new", expanded=True)
                    st.markdown(answer)
                    chat_store.add_message(chat_id, "assistant", answer, tool_trace)

                except Exception as e:
                    error_msg = describe_agent_error(e)
                    st.error(error_msg)
                    chat_store.add_message(chat_id, "assistant", error_msg)

        # Refresh so the sidebar shows the new/updated chat
        st.rerun()


def main():
    start_docling_preload()
    init_session_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
