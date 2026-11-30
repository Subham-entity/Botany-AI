import os
import requests
import json

def search_local_nurseries(location: str) -> str:
    """
    Queries the live Google Places data via Serper API to find authentic plant 
    nurseries, garden centers, and seed shops in any location globally.
    """
    # 1. Grab the API token safely from the environment
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return "Error: Serper API key missing. Unable to complete live location routing."

    url = "https://google.serper.dev/places"
    
    # Dynamically build the search query based on user input location
    payload = json.dumps({
        "q": f"plant nursery garden center seed shop in {location}"
    })
    
    headers = {
        'X-API-KEY': api_key,
        'Content-Type': 'application/json'
    }

    try:
        # 2. Fire the live network request
        response = requests.post(url, headers=headers, data=payload, timeout=10)
        data = response.json()
        
        # 3. Parse and structure the live Google Maps results
        places = data.get("places", [])
        if not places:
            return f"I searched live directories but couldn't find any verified nurseries listed in '{location}'."
        
        results_summary = f"### Verified Plant Nurseries in {location.title()} (Live Data):\n"
        for i, place in enumerate(places[:3], 1): # Fetch top 3 closest matches
            name = place.get("title", "Unknown Shop")
            address = place.get("address", "No address listed")
            rating = place.get("rating", "No ratings yet")
            
            results_summary += f"{i}. **{name}**\n"
            results_summary += f"   📍 Address: {address}\n"
            results_summary += f"   ⭐ Rating: {rating}/5\n\n"
            
        return results_summary

    except Exception as e:
        return f"Live data stream interrupted. Failed to query map engines: {e}"