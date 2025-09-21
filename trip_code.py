!pip cache purge
!pip install -U -q "google-genai==1.7.0"

import google.genai as genai
import google.genai.types as types
from google.api_core import retry
import json
import pandas as pd
from IPython.display import display, HTML, Markdown
import io
import base64
from datetime import datetime, timedelta
import uuid
import logging
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

genai.__version__

from kaggle_secrets import UserSecretsClient
GOOGLE_API_KEY = UserSecretsClient().get_secret("GOOGLE_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY)

# Configure retry policy
is_retriable = lambda e: (isinstance(e, genai.errors.APIError) and e.code in {429, 503})
genai.models.Models.generate_content = retry.Retry(predicate=is_retriable)(genai.models.Models.generate_content)

def fetch_real_time_info(destination: str, start_date: str, end_date: str) -> list:
    """Fetches real-time weather and travel advisories using the Google Search tool."""
    # More reliable query format
    month_year = datetime.strptime(start_date, "%Y-%m-%d").strftime("%B %Y")
    query = (f"Weather forecast AND travel advisories for {destination} for {month_year}")
    print(f"🔍 Searching for: \"{query}\"")

    try:
        search_config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        )
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=query,
            config=search_config
        )
        documents = [part.inline_data.data for part in response.candidates[0].content.parts if hasattr(part, 'inline_data')]
        if not documents:
            logger.warning("No search results found for weather/advisories.")
            print("⚠️ Could not retrieve real-time weather/advisory data. The plan will be generated without it.")
            return ["No specific real-time weather or advisory information could be found."]
        # Return the top 2-3 most relevant snippets
        return [re.sub(r'\s+', ' ', doc).strip()[:800] for doc in documents[:3]]
    except Exception as e:
        logger.error(f"Error fetching real-time info: {str(e)}")
        print(f"⚠️ An error occurred while fetching real-time data: {e}. The plan will proceed without it.")
        return ["Error retrieving real-time information."]

def translate_text(text: str, target_language: str) -> str:
    """Translates text using the Gemini model."""
    if target_language.lower() == "english":
        return text
    print(f"🌐 Translating itinerary to {target_language}...")
    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=f"Translate the following JSON object to {target_language}. Keep the JSON structure and keys intact, only translate the string values: {text}"
        )
        return response.candidates[0].content.parts[0].text
    except Exception as e:
        logger.error(f"Translation failed: {str(e)}")
        return text # Fallback to original text

# V3 schema with multi-modal transport options
itinerary_schema = {
    "type": "object",
    "properties": {
        "trip_title": {"type": "string"},
        "destination": {"type": "string"},
        "travel_dates": {"type": "string"},
        "weather_forecast": {"type": "string"},
        "travel_advisory_risk": {"type": "string"},
        "transport_options": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "plan_title": {"type": "string"}, # e.g., "Fastest Route" or "Budget-Friendly Journey"
                    "total_transport_cost": {"type": "number"},
                    "justification": {"type": "string"}, # Why this plan is recommended
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string"}, # Train, Bus, Flight
                                "from": {"type": "string"},
                                "to": {"type": "string"},
                                "details": {"type": "string"},
                                "cost": {"type": "number"}
                            }, "required": ["mode", "from", "to", "cost"]
                        }
                    }
                }, "required": ["plan_title", "total_transport_cost", "justification", "steps"]
            }
        },
        "accommodation_plan": {
            "type": "object",
            "properties": {
                "details": {"type": "string"},
                "cost": {"type": "number"}
            }
        },
        "daily_plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "day": {"type": "number"},
                    "theme": {"type": "string"},
                    "activities": {"type": "string"}
                }, "required": ["day", "theme", "activities"]
            }
        },
        "overall_budget_summary": {
            "type": "object",
            "properties": {
                "note": {"type": "string"},
                "estimated_total_min": {"type": "number"},
                "estimated_total_max": {"type": "number"}
            }, "required": ["note", "estimated_total_min", "estimated_total_max"]
        }
    },
    "required": ["trip_title", "destination", "travel_dates", "weather_forecast", "travel_advisory_risk", "transport_options", "daily_plan", "overall_budget_summary"]
}


# Generate styled HTML output for the V3 itinerary
def generate_html_output(itinerary: dict) -> str:
    # --- Transport Options HTML ---
    transport_html = ""
    for i, plan in enumerate(itinerary.get("transport_options", [])):
        steps_html = ""
        for step in plan.get("steps", []):
            steps_html += f"<li><b>{step['mode']}</b> from {step['from']} to {step['to']} (Est. ₹{step.get('cost', 0):,})</li>"
        transport_html += f"""
        <div class="transport-card">
            <h4>Option {i+1}: {plan.get('plan_title', 'N/A')}</h4>
            <p><b>Justification:</b> <em>{plan.get('justification', 'N/A')}</em></p>
            <ul>{steps_html}</ul>
            <p class="total-cost">Total Estimated Transport Cost: ₹{plan.get('total_transport_cost', 0):,}</p>
        </div>
        """

    # --- Daily Plan HTML ---
    daily_plan_html = ""
    for day_plan in itinerary.get("daily_plan", []):
        daily_plan_html += f"""
        <div class="day-card">
            <h4>Day {day_plan.get('day', 'N/A')}: {day_plan.get('theme', '')}</h4>
            <p>{day_plan.get('activities', 'N/A')}</p>
        </div>
        """

    # --- Accommodation HTML ---
    accommodation_html = ""
    if "accommodation_plan" in itinerary and itinerary["accommodation_plan"] and itinerary["accommodation_plan"].get('cost', 0) > 0:
        accommodation_html = f"""
        <div class="card">
            <h3>🏨 Accommodation Plan</h3>
            <p>{itinerary['accommodation_plan'].get('details', 'N/A')}</p>
            <p class="total-cost">Estimated Cost: ₹{itinerary['accommodation_plan'].get('cost', 0):,}</p>
        </div>
        """

    # --- Main HTML structure ---
    html_content = f"""
    <!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
    <title>Your Personalized Trip Itinerary</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #f8f9fa; margin: 20px; color: #343a40; }}
        .container {{ max-width: 900px; margin: auto; background: #fff; padding: 30px; border-radius: 12px; box-shadow: 0 6px 25px rgba(0,0,0,0.1); }}
        h1, h2, h3, h4 {{ color: #2c3e50; }}
        h1 {{ text-align: center; font-size: 2.5em; margin-bottom: 10px; }}
        h2 {{ text-align: center; font-size: 1.5em; margin-top: 0; color: #34495e; font-weight: 400; }}
        .card {{ background: #ffffff; border: 1px solid #e9ecef; padding: 20px; margin-bottom: 20px; border-radius: 8px; }}
        .alert-card {{ background: #fff3cd; border-left: 5px solid #ffc107; }}
        .risk-card {{ background: #f8d7da; border-left: 5px solid #dc3545; }}
        .transport-card {{ background: #e9f7ef; border: 1px solid #d1e7dd; padding: 15px; margin-top: 15px; border-radius: 5px; }}
        .day-card, .budget-card {{ background: #fdfdfe; padding: 20px; margin-top: 15px; border-radius: 5px; border: 1px solid #eee; }}
        ul {{ list-style-type: '✈️ '; padding-left: 20px; }}
        li {{ margin-bottom: 10px; line-height: 1.6; }}
        b {{ color: #2c3e50; }}
        .total-cost {{ font-weight: bold; text-align: right; color: #28a745; }}
    </style>
    </head><body><div class="container">
        <h1>{itinerary.get('trip_title', 'Your Trip Itinerary')}</h1>
        <h2>{itinerary.get('destination', '')} | {itinerary.get('travel_dates', '')}</h2>

        <div class="card risk-card"><h3>⚠️ Travel Advisory & Risk Assessment</h3><p>{itinerary.get('travel_advisory_risk', 'No specific risks reported.')}</p></div>
        <div class="card alert-card"><h3>🌦️ Weather Forecast</h3><p>{itinerary.get('weather_forecast', 'Not available.')}</p></div>
        <div class="card"><h3> транспорт Options</h3>{transport_html}</div>
        {accommodation_html}
        <div class="card"><h3>📅 Daily Itinerary</h3>{daily_plan_html}</div>
        <div class="card budget-card"><h3>💰 Overall Budget Summary</h3><p>{itinerary.get('overall_budget_summary', {}).get('note', '')}</p>
        <p class="total-cost">Estimated Range: ₹{itinerary.get('overall_budget_summary', {}).get('estimated_total_min', 0):,} - ₹{itinerary.get('overall_budget_summary', {}).get('estimated_total_max', 0):,}</p></div>
    </div></body></html>
    """
    return html_content


def create_personalized_itinerary(
    origin: str,
    destination: str,
    start_date_str: str,
    duration_days: int,
    interests: str,
    hotel_stay_required: bool,
    language: str = "English"
):
    print("🚀 Starting itinerary generation...")
    # Calculate travel dates
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = start_date + timedelta(days=duration_days - 1)
    travel_dates_str = f"{start_date.strftime('%d %b %Y')} to {end_date.strftime('%d %b %Y')}"

    # 1. Fetch real-time weather and advisories
    print("\n" + "="*50)
    print("STEP 1: Fetching Real-Time Weather and Travel Advisories")
    print("="*50)
    real_time_context = fetch_real_time_info(destination, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))

    # 2. Construct a detailed prompt for the AI Travel Agent
    hotel_instruction = "Plan for a comfortable mid-range hotel stay and include its estimated cost in the budget." if hotel_stay_required else "No hotel stay is required. Set accommodation cost to 0."

    itinerary_prompt = f"""
    You are an expert travel agent from India. Your task is to create a safe, logical, and detailed travel plan.

    **Travel Request:**
    - **From**: {origin}
    - **To**: {destination}
    - **Dates**: {travel_dates_str} ({duration_days} days)
    - **Interests**: {interests}
    - **Hotel Required**: {'Yes' if hotel_stay_required else 'No'}

    **Critical Real-Time Context (Ground your entire plan in this):**
    - **Weather & Advisories**: {' '.join(real_time_context)}

    **Your Detailed Instructions:**
    1.  **Risk Analysis**: Based *only* on the provided context, write a `travel_advisory_risk` summary. If the context indicates risks (e.g., monsoon in a hill station), state the risk clearly.
    2.  **Multi-Modal Transport Plan**: This is the most important part.
        -   Recognize that the origin city ({origin}) might not have an airport.
        -   Create at least TWO distinct, logical, multi-step `transport_options` from origin to destination.
        -   For each option, create a step-by-step journey using the most logical combination of **Train, Bus, and Flight**. For example: Train from Nandyal to Hyderabad, then Flight to Delhi, then Flight to Leh.
        -   Give each plan a `plan_title` (e.g., "Fastest Route via Flights", "Scenic Budget Train Journey").
        -   Provide a `justification` for each plan, considering safety, cost, and time, based on the real-time context.
        -   Estimate a realistic `cost` for each step and a `total_transport_cost` for the entire plan.
    3.  **Accommodation Plan**: {hotel_instruction} If required, suggest a type of stay and estimate the total cost for the duration.
    4.  **Daily Itinerary**: Create a `daily_plan` based on the traveler's interests. Be creative and practical.
    5.  **Budget Summary**: Create an `overall_budget_summary`. Calculate a min/max range for the entire trip based on the cheapest transport option and daily expenses (estimate ₹2500/day for food/local travel).
    6.  **Final Output**: Populate every field in the provided JSON schema with accurate and logical information. All costs must be numbers.
    """

    # 3. Generate the structured itinerary
    print("\n" + "="*50)
    print("STEP 2: Generating Intelligent Travel Plan with Gemini")
    print("="*50)
    try:
        itinerary_response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=itinerary_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=itinerary_schema
            )
        )
        itinerary_output = json.loads(itinerary_response.text)
        print("✅ Itinerary generated successfully!")
    except Exception as e:
        logger.error(f"Itinerary generation failed: {e}")
        print(f"❌ Critical Error: Could not generate the itinerary. Gemini API call failed: {e}")
        return {"error": str(e)}, f"<html><body><h1>Error</h1><p>Failed to generate itinerary. Please check your API key and the model's availability. Error: {e}</p></body></html>"


    # 4. Translate if necessary
    print("\n" + "="*50)
    print("STEP 3: Translating and Finalizing Output")
    print("="*50)
    translated_output_str = translate_text(json.dumps(itinerary_output), language)
    try:
        final_itinerary = json.loads(translated_output_str)
    except json.JSONDecodeError:
        logger.error("Failed to decode translated JSON. Falling back to original.")
        final_itinerary = itinerary_output

    # 5. Generate HTML
    html_output = generate_html_output(final_itinerary)
    print("✅ HTML report created.")
    print("\n🎉 Process Complete! Displaying your personalized travel plan.")
    return final_itinerary, html_output



# Example Usage - Advanced Multi-Modal Routing
origin = "Nandyal, Andhra Pradesh"
destination = "Leh, Ladakh"
start_date_str = "2025-09-17" # Good season for Ladakh
duration_days = 7
interests = "monasteries, high-altitude lakes like Pangong, scenic drives, and local culture"
hotel_stay_required = True
language = "English"

# --- Generate the Itinerary ---
final_json, final_html = create_personalized_itinerary(
    origin, destination, start_date_str, duration_days, interests, hotel_stay_required, language
)

# --- Display the Final Report ---
display(HTML(final_html))

# --- For debugging, display the raw JSON output ---
display(Markdown("--- \n ## Raw JSON Output (Debug)"))
print(json.dumps(final_json, indent=2, ensure_ascii=False))






