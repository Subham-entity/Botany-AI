import os
import streamlit as st
import PIL.Image
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from config import get_agent_config
import rag_engine
from skills import search_skill 

load_dotenv()

st.set_page_config(page_title="Botany.AI", page_icon="🌿", layout="centered")

# --- SESSION STATE INITIALIZATION (Moved to top to prevent conditional bugs) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "client" not in st.session_state:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            st.error("Missing GEMINI_API_KEY. Please configure it in your local .env file or Streamlit secrets.")
            st.stop()
            
    st.session_state.client = genai.Client(api_key=api_key)
    rag_engine.initialize_knowledge_base(client=st.session_state.client)

if "chat" not in st.session_state:
    agent_config = get_agent_config()
    agent_config.tools = [search_skill.search_local_nurseries]
    
    st.session_state.chat = st.session_state.client.chats.create(
        model="gemini-2.5-flash",
        config=agent_config
    )

# --- UI HEADER & INTRO CARD ---
st.title("🌿 Botany.AI")
st.caption("Your autonomous botanical intelligence & gardening companion")

# Intro task list automatically disappears when the message log populates
if len(st.session_state.messages) == 0:
    st.markdown("""
    ### What I can do for you:
    * **Smart Plant Care & RAG Diagnostics** — Provide custom, verified care tips using dedicated local botanical archives.
    * **Botany.AI Vision** — Analyze photos of leaves or plants to instantly identify species and detect disease vectors.
    * **Live Global Nursery Routing** — Connect directly to active maps data to find verified nurseries and seed shops near you.
    """)
    st.write("---")

# Guardrail function adapted for Streamlit
def passes_guardrail(text):
    tp_lower = text.lower().strip()
    forbidden = ["code", "script", "recipe", "medical", "finance", "invest", "legal"]
    for topic in forbidden:
        if topic in tp_lower:
            return False, f"Security Guardrail: I cannot discuss '{topic}'. I'm optimized for gardening."
    return True, text

# Display chat history elegantly (Natively aligns User to Right, Assistant to Left)
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🌿"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# --- SIDEBAR TOOLS ---
st.sidebar.header("📸 Botany.AI vision")
uploaded_file = st.sidebar.file_uploader("Upload an image of a plant to identify or inspect health:", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.sidebar.image(uploaded_file, caption="Uploaded Image Asset", use_container_width=True)

# Add a visual separator line in the sidebar
st.sidebar.write("---")

# --- NEW CHAT RESET BUTTON ---
if st.sidebar.button("➕ New Chat", use_container_width=True):
    # 1. Clear out the visual message lists
    st.session_state.messages = []
    
    # 2. Re-initialize a brand new Gemini chat thread to drop past context memory
    agent_config = get_agent_config()
    agent_config.tools = [search_skill.search_local_nurseries]
    st.session_state.chat = st.session_state.client.chats.create(
        model="gemini-2.5-flash",
        config=agent_config
    )
    
    # 3. Instantly rerun the app to refresh the UI view back to day one
    st.rerun()

# --- MAIN CHAT INPUT LOOP ---
if user_query := st.chat_input("Ask Botany.AI about plant care, soil, or nearby nurseries..."):
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    is_safe, feedback = passes_guardrail(user_query)
    
    if not is_safe:
        with st.chat_message("assistant", avatar="🌿"):
            st.error(feedback)
        st.session_state.messages.append({"role": "assistant", "content": feedback})
        # REMOVED st.rerun() from here
    else:
        with st.chat_message("assistant", avatar="🌿"):
            with st.spinner("Analyzing data streams..."):
                try:
                    pil_image = None
                    if uploaded_file:
                        pil_image = PIL.Image.open(uploaded_file)

                    if not pil_image:
                        context = rag_engine.retrieve_relevant_context(user_query)
                        if context:
                            payload = f"[Botanical Archive Context: {context}]\n\nUser Query: {user_query}"
                        else:
                            payload = user_query
                    else:
                        payload = [user_query, pil_image]

                    response = st.session_state.chat.send_message(payload)
                    
                    if response and response.text:
                        st.markdown(response.text)
                        st.session_state.messages.append({"role": "assistant", "content": response.text})
                    else:
                        st.warning("Botany.AI returned an empty response.")
                    
                except APIError as e:
                    is_quota_exhausted = (
                        e.code == 429 
                        or e.status == "RESOURCE_EXHAUSTED"
                        or "quota" in str(e).lower()
                        or "exhausted" in str(e).lower()
                        or "limit" in str(e).lower()
                    )
                    if is_quota_exhausted:
                        st.markdown(
                            """
                            <div style="
                                background-color: rgba(255, 75, 75, 0.1);
                                border: 1px solid rgba(255, 75, 75, 0.3);
                                padding: 1.2rem;
                                border-radius: 8px;
                                margin: 1rem 0;
                                font-family: sans-serif;
                            ">
                                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 0.5rem;">
                                    <span style="font-size: 1.4rem;">🚫</span>
                                    <strong style="color: #ff4b4b; font-size: 1rem;">API Quota Exhausted</strong>
                                </div>
                                <p style="color: #fafafa; margin: 0; font-size: 0.9rem; line-height: 1.4;">
                                    You have exhausted your Gemini API tokens. Please check your Google AI Studio quota limits or configure a new <code>GEMINI_API_KEY</code>.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": "🚫 **API Quota Exhausted**: You have exhausted your Gemini API tokens. Please check your Google AI Studio quota limits or configure a new GEMINI_API_KEY."
                        })
                    else:
                        st.error(f"API Error ({e.code}): {e.message or e}")
                        st.session_state.messages.append({"role": "assistant", "content": f"API Error ({e.code}): {e.message or e}"})
                except Exception as e:
                    is_quota_exhausted = (
                        "429" in str(e)
                        or "quota" in str(e).lower()
                        or "exhausted" in str(e).lower()
                        or "limit" in str(e).lower()
                    )
                    if is_quota_exhausted:
                        st.markdown(
                            """
                            <div style="
                                background-color: rgba(255, 75, 75, 0.1);
                                border: 1px solid rgba(255, 75, 75, 0.3);
                                padding: 1.2rem;
                                border-radius: 8px;
                                margin: 1rem 0;
                                font-family: sans-serif;
                            ">
                                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 0.5rem;">
                                    <span style="font-size: 1.4rem;">🚫</span>
                                    <strong style="color: #ff4b4b; font-size: 1rem;">API Quota Exhausted</strong>
                                </div>
                                <p style="color: #fafafa; margin: 0; font-size: 0.9rem; line-height: 1.4;">
                                    You have exhausted your Gemini API tokens. Please check your Google AI Studio quota limits or configure a new <code>GEMINI_API_KEY</code>.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": "🚫 **API Quota Exhausted**: You have exhausted your Gemini API tokens. Please check your Google AI Studio quota limits or configure a new GEMINI_API_KEY."
                        })
                    else:
                        st.error(f"Execution Error: {e}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Execution Error: {e}"})