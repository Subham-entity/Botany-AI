import os
import PIL.Image

def is_image_query(user_input: str) -> bool:
    """
    Check if the user input is an image query.
    Syntax: IMAGE:path/to/image.jpg [Prompt]
    """
    return user_input.upper().startswith("IMAGE:")

def parse_and_validate_image(user_input: str):
    """
    Parses and validates user input for image metadata and location.
    Syntax: 'IMAGE: path/to/image.jpg Describe this plant'
    
    Returns:
        tuple: (image_data, prompt_text, error_message)
            - image_data: PIL.Image object if loaded, else None
            - prompt_text: The accompanying instruction/prompt
            - error_message: An error description if validation/loading failed
    """
    parts = user_input.split(" ", 1)
    raw_prefix = parts[0]
    image_path = raw_prefix[6:].strip()
    
    prompt_text = parts[1].strip() if len(parts) > 1 else "Describe this plant and its health."
    
    if not os.path.exists(image_path):
        return None, None, f"Could not find the image at path: '{image_path}'. Check filename or path."
        
    try:
        image_data = PIL.Image.open(image_path)
        return image_data, prompt_text, None
    except Exception as e:
        return None, None, f"Error opening image '{image_path}': {e}"

def analyze_plant_image(chat_session, image_data, prompt_text):
    """
    Dispatches the image analysis request to the Gemini model via the provided chat session.
    
    Args:
        chat_session: The active chat session instance.
        image_data: Loaded PIL.Image object.
        prompt_text: Text instructions for the model.
        
    Returns:
        The response object returned from chat_session.send_message.
    """
    payload = [prompt_text, image_data]
    return chat_session.send_message(payload)
