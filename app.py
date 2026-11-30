import os
from dotenv import load_dotenv
from google import genai
from google.genai import types # Important for types safety
from config import get_agent_config
import rag_engine
from skills.search_skill import search_local_nurseries
import skills.identification_skill as identification_skill

load_dotenv()

# ==========================================
# Security Guardrails Layer (Model Armor Principles)
# ==========================================

def run_security_guardrails(text_prompt: str, image_bytes=None) -> (bool, str):
    """
    Screens incoming user input for potential prompt injections or scope violations.
    """
    tp_lower = text_prompt.lower().strip()
    
    # 1. Image Check - If they provide a valid image, relax the strict text requirement
    if image_bytes:
        # As long as there is an image, we let it pass to the multimodal model
        pass
    else:
        # If it's pure text, ensure they aren't completely off-topic
        forbidden_topics = ["code", "script", "recipe", "medical", "finance", "invest", "legal"]
        for topic in forbidden_topics:
            if topic in tp_lower:
                return (False, f"Security Guardrail: I am configured only to assist with gardening. I cannot discuss '{topic}'.")

    if len(text_prompt) > 2000:
         return (False, "Security Guardrail: This prompt is too long.")

    return (True, text_prompt)

# ==========================================

def rewrite_query_for_rag(client, chat_session, current_user_message: str) -> str:
    history = chat_session.get_history()
    if not history: return current_user_message
    rewriter_prompt = (
        f"Analyze the following conversation history and the latest user message.\n"
        f"If the latest message uses pronouns like 'it', 'this', or refers to an implicit plant from earlier, "
        f"rewrite the message to be a standalone, explicit search query suitable for a vector database lookup.\n"
        f"Otherwise return it exactly.\n\n"
        f"Latest User Message: {current_user_message}"
    )
    # Using temperature 0.0 for strict, deterministic rewriting
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=rewriter_prompt,
        config=types.GenerateContentConfig(temperature=0.0) 
    )
    return response.text.strip()

def run_agent_system_loop():
    client = genai.Client()
    
    # Initialize our Day 3 FAISS data index
    rag_engine.initialize_knowledge_base()
    
    agent_config = get_agent_config()
    agent_config.tools = [search_local_nurseries]
    
    chat = client.chats.create(
        model="gemini-2.5-flash",
        config=agent_config
    )
    
    print("\n==========================================================")
    print("Sprout Companion (Multimodal & Guardrails) Active! 🌿👁️🛡️")
    print("----------------------------------------------------------")
    print(" To analyze an image, use the syntax: 'IMAGE: path/to/image.jpg Describe this plant'.")
    print("==========================================================\n")
    
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['exit', 'quit']:
                print("\nSprout Companion: Happy gardening! See you next time. 🌿")
                break
            if not user_input.strip():
                continue
            
            # --- SKILL DELEGATION ---
            image_data = None
            
            if identification_skill.is_image_query(user_input):
                image_data, prompt_text, error_message = identification_skill.parse_and_validate_image(user_input)
                if error_message:
                    print(f"   [Error] -> {error_message}")
                    continue
                print(f"   [Debug] -> Validated image path: Preparing multimodal analysis.")
            else:
                prompt_text = user_input

            # ==========================================
            # --- Execution of Security Guardrails ---
            # ==========================================
            is_allowed, outcome_text = run_security_guardrails(prompt_text, image_data)
            
            if not is_allowed:
                # If guardrail triggers, intercept, print the warning, and skip sending to Gemini.
                print(f"\n🛡️ [SECURITY INTERCEPT]: {outcome_text}\n")
                print("-" * 40)
                continue # Skip this loop turn

            # If allowed, use the prompt (outcome_text might be different if filtered)
            guarded_prompt = outcome_text

            # 3. Resolve pronouns using rewriter function (for text queries only)
            if not image_data:
                search_query = rewrite_query_for_rag(client, chat, guarded_prompt)
                print(f"  [Debug - Vector Search Query used]: '{search_query}'")
                
                # 4. Search the local FAISS index
                retrieved_context = rag_engine.retrieve_relevant_context(search_query)
                
                # 5. Build context-augmented payload if matches are found
                if retrieved_context:
                    guarded_prompt = (
                        f"Verified Context: {retrieved_context}\n\n"
                        f"User Question: {guarded_prompt}"
                    )

                response = chat.send_message(guarded_prompt)
            else:
                # 6. Dispatch the prompt and image using our identification skill
                response = identification_skill.analyze_plant_image(chat, image_data, guarded_prompt)

            print(f"\nSprout Companion:\n{response.text}\n")
            print("-" * 40)
            
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break

if __name__ == "__main__":
    run_agent_system_loop()