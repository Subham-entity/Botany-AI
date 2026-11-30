import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from config import get_agent_config

load_dotenv()
client = genai.Client()

chat = client.chats.create(
    model="gemini-2.5-flash",
    config=get_agent_config()
)

def send_message_with_retry(chat_session, message_text, max_retries=3, initial_delay=2):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            # Attempt to send the message
            response = chat_session.send_message(message_text)
            return response
        except ServerError as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                print(f"⚠️ Server busy (503). Retrying in {delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
                delay *= 2  # Double the wait time for the next attempt
            else:
                raise e
    # Final attempt if loop finishes without returning
    return chat_session.send_message(message_text)

# Run the test using our new protected wrapper
print("Initializing protected chat sequence...")
try:
    res1 = send_message_with_retry(chat, "Hi, I am setting up a small herb garden on my kitchen windowsill.")
    res2 = send_message_with_retry(chat, "Which herbs grow fastest there?")

    print("\n--- Inspecting Active SDK Memory ---")
    history = chat.get_history()
    for message in history:
        print(f"[{message.role.upper()}]: {message.parts[0].text}\n")
    print("------------------------------------")
    
except Exception as final_error:
    print(f"\n❌ Execution failed after retries: {final_error}")