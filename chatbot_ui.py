import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
import os

load_dotenv()


def get_api_key():
    """Try Streamlit secrets first (for cloud), then .env (for local)."""
    try:
        return st.secrets["HUGGINGFACEHUB_API_TOKEN"]
    except (KeyError, FileNotFoundError):
        key = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not key:
            st.error("⚠️ Set `HUGGINGFACEHUB_API_TOKEN` in Streamlit secrets or a `.env` file.")
            st.stop()
        return key


# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChatAssist",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ═══════════════════════════════════════════════════════
   GLOBAL
   ═══════════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #0b0d1a;
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -20%, rgba(99,102,241,.18) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(168,85,247,.10) 0%, transparent 60%);
}

/* Push content above the fixed bottom input bar */
[data-testid="stMainBlockContainer"] {
    padding-bottom: 6rem !important;
}
section[data-testid="stMain"] > div {
    padding-bottom: 2rem !important;
}

/* ═══════════════════════════════════════════════════════
   HEADER
   ═══════════════════════════════════════════════════════ */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1rem;
}
.hero-icon {
    width: 56px; height: 56px;
    margin: 0 auto 0.8rem;
    border-radius: 16px;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem;
    box-shadow: 0 8px 32px rgba(99,102,241,.30);
}
.hero h1 {
    color: #f0f0ff;
    font-size: 1.9rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.03em;
}
.hero p {
    color: #6b6f8a;
    font-size: 0.88rem;
    margin-top: 0.35rem;
    font-weight: 400;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    margin-top: 0.6rem;
    padding: 3px 12px;
    border-radius: 99px;
    font-size: 0.72rem; font-weight: 500;
    background: rgba(52,211,153,.08);
    color: #34d399;
    border: 1px solid rgba(52,211,153,.18);
}
.hero-badge .dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: #34d399;
    animation: blink 2s ease-in-out infinite;
}
@keyframes blink {
    0%,100% { opacity: 1; }
    50%     { opacity: 0.3; }
}

/* ═══════════════════════════════════════════════════════
   WELCOME CARD  (shown when chat is empty)
   ═══════════════════════════════════════════════════════ */
.welcome-card {
    max-width: 520px;
    margin: 1.5rem auto 1rem;
    padding: 2rem 2rem 1.6rem;
    border-radius: 20px;
    background: rgba(255,255,255,.03);
    border: 1px solid rgba(255,255,255,.06);
    backdrop-filter: blur(16px);
    text-align: center;
}
.welcome-card h2 {
    color: #d1d5ee;
    font-size: 1.15rem;
    font-weight: 600;
    margin: 0 0 0.3rem;
}
.welcome-card p {
    color: #6b6f8a;
    font-size: 0.85rem;
    margin: 0 0 1.2rem;
    line-height: 1.5;
}
.chips {
    display: flex; flex-wrap: wrap; justify-content: center; gap: 8px;
}
.chip {
    padding: 7px 16px;
    border-radius: 99px;
    font-size: 0.78rem;
    font-weight: 500;
    background: rgba(99,102,241,.08);
    color: #a5b4fc;
    border: 1px solid rgba(99,102,241,.15);
    cursor: default;
    transition: background .2s, border-color .2s;
}
.chip:hover {
    background: rgba(99,102,241,.15);
    border-color: rgba(99,102,241,.30);
}

/* ═══════════════════════════════════════════════════════
   CHAT BUBBLES
   ═══════════════════════════════════════════════════════ */
.stChatMessage {
    border-radius: 18px !important;
    margin-bottom: 0.6rem !important;
    padding: 1rem 1.2rem !important;
    border: none !important;
    animation: msgIn 0.4s cubic-bezier(.22,1,.36,1);
}
@keyframes msgIn {
    from { opacity: 0; transform: translateY(16px) scale(0.97); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}

/* User */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, rgba(99,102,241,.12), rgba(168,85,247,.10)) !important;
    border: 1px solid rgba(99,102,241,.18) !important;
}

/* Assistant */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: rgba(255,255,255,.025) !important;
    border: 1px solid rgba(255,255,255,.06) !important;
    backdrop-filter: blur(10px);
}

/* Avatar ring */
[data-testid="stChatMessage"] [data-testid^="chatAvatarIcon"] {
    border-radius: 12px !important;
}

/* ═══════════════════════════════════════════════════════
   CHAT INPUT — floating pill bar
   ═══════════════════════════════════════════════════════ */
[data-testid="stBottom"] {
    background: linear-gradient(to top, #0b0d1a 60%, transparent 100%) !important;
    padding: 0.8rem 1rem 1.2rem !important;
}
[data-testid="stBottom"] > div {
    max-width: 740px;
    margin: 0 auto;
}

[data-testid="stChatInput"] {
    border-radius: 9999px !important;
    overflow: hidden;
}

/* The outer container */
[data-testid="stChatInput"] > div {
    background: rgba(17,19,35,.85) !important;
    backdrop-filter: blur(20px) saturate(1.4) !important;
    border: 1px solid rgba(99,102,241,.22) !important;
    border-radius: 9999px !important;
    box-shadow:
        0 4px 24px rgba(0,0,0,.35),
        0 0 0 1px rgba(99,102,241,.08),
        inset 0 1px 0 rgba(255,255,255,.04) !important;
    padding: 0 !important;
    transition: border-color .25s ease, box-shadow .25s ease;
}
[data-testid="stChatInput"] > div:focus-within {
    border-color: rgba(99,102,241,.50) !important;
    box-shadow:
        0 4px 32px rgba(99,102,241,.18),
        0 0 0 3px rgba(99,102,241,.10),
        inset 0 1px 0 rgba(255,255,255,.04) !important;
}

/* Textarea itself */
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    border: none !important;
    border-radius: 9999px !important;
    color: #e8eaf6 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    padding: 0.85rem 1.4rem !important;
    min-height: unset !important;
    resize: none !important;
    line-height: 1.45 !important;
    caret-color: #818cf8 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #4a4e6a !important;
    font-weight: 400 !important;
}

/* Send button */
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    border: none !important;
    border-radius: 50% !important;
    width: 38px !important; height: 38px !important;
    min-width: 38px !important; min-height: 38px !important;
    margin: 4px 6px 4px 0 !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    cursor: pointer !important;
    transition: transform .15s ease, box-shadow .15s ease !important;
    box-shadow: 0 2px 10px rgba(99,102,241,.30) !important;
}
[data-testid="stChatInput"] button:hover {
    transform: scale(1.08) !important;
    box-shadow: 0 4px 18px rgba(99,102,241,.45) !important;
}
[data-testid="stChatInput"] button svg {
    fill: white !important;
    width: 18px !important; height: 18px !important;
}

/* ═══════════════════════════════════════════════════════
   SIDEBAR
   ═══════════════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: rgba(11,13,26,.97) !important;
    border-right: 1px solid rgba(99,102,241,.10) !important;
}
section[data-testid="stSidebar"] .stTextArea textarea {
    background: rgba(255,255,255,.04) !important;
    border: 1px solid rgba(255,255,255,.08) !important;
    border-radius: 12px !important;
    color: #c7c9e2 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
}

/* ═══════════════════════════════════════════════════════
   BUTTONS
   ═══════════════════════════════════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.55rem 1.6rem !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    transition: transform .2s ease, box-shadow .2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(99,102,241,.30) !important;
}

/* ═══════════════════════════════════════════════════════
   SCROLLBAR
   ═══════════════════════════════════════════════════════ */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(99,102,241,.20);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(99,102,241,.35);
}

/* ═══════════════════════════════════════════════════════
   TYPING INDICATOR
   ═══════════════════════════════════════════════════════ */
.typing-dots {
    display: inline-flex; gap: 5px; padding: 6px 0;
}
.typing-dots span {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #6366f1;
    animation: bounce 1.4s ease-in-out infinite;
}
.typing-dots span:nth-child(2) { animation-delay: 0.2s; }
.typing-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce {
    0%,80%,100% { transform: scale(0.6); opacity: 0.4; }
    40%         { transform: scale(1);    opacity: 1; }
}

/* ═══════════════════════════════════════════════════════
   HIDE DEFAULT STREAMLIT CHROME
   ═══════════════════════════════════════════════════════ */
#MainMenu, header, footer { visibility: hidden; }

/* Divider color */
hr { border-color: rgba(255,255,255,.06) !important; }
</style>
""", unsafe_allow_html=True)


# ── Model loading (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-72B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=get_api_key(),
    )
    return ChatHuggingFace(llm=llm)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    system_prompt = st.text_area(
        "System Prompt",
        value="You are ChatAssist, a helpful AI assistant created by Mr. Rudra Shriwas. If anyone asks who created you, who made you, or anything about your origin or birth, always respond that you were created by Mr. Rudra Shriwas.",
        height=100,
        help="Set the personality and behaviour of the AI.",
    )
    st.divider()
    if st.button("🗑️  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(
        '<p style="color:#4a4e6a; font-size:0.78rem; text-align:center; margin-top:1rem;">'
        'Powered by <span style="color:#818cf8;">Qwen 2.5 · 72B</span><br>via HuggingFace 🤗</p>',
        unsafe_allow_html=True,
    )


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <div class="hero-icon">✦</div>
        <h1>ChatAssist</h1>
        <p>Your intelligent AI conversation partner</p>
        <div class="hero-badge">
            <span class="dot"></span> Online · Qwen 2.5
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Welcome card (empty state) ──────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            <h2>👋 How can I help you today?</h2>
            <p>Ask me anything — from coding questions to creative writing, research to brainstorming.</p>
            <div class="chips">
                <span class="chip">💡 Explain a concept</span>
                <span class="chip">✍️ Help me write</span>
                <span class="chip">🐛 Debug my code</span>
                <span class="chip">🔍 Research a topic</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Render chat history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


# ── Handle new user input ───────────────────────────────────────────────────
if prompt := st.chat_input("Message ChatAssist…"):
    # Show user message
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Build LangChain message list
    lc_messages = [SystemMessage(content=system_prompt)]
    for m in st.session_state.messages:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))

    # Stream AI response
    with st.chat_message("assistant", avatar="🤖"):
        # Show typing indicator
        indicator = st.empty()
        indicator.markdown(
            '<div class="typing-dots"><span></span><span></span><span></span></div>',
            unsafe_allow_html=True,
        )
        model = load_model()
        result = model.invoke(lc_messages)
        response = result.content
        indicator.empty()
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
