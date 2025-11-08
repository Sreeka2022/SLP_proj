# ==========================================================
# AI-Driven Assistant for Emergency Dispatch (Offline + Map + Chat)
# From Voice to Action - Final Professional Version
# ==========================================================

import os
import re
import json
import speech_recognition as sr
import pyttsx3
import spacy
import streamlit as st
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim

# --------------------------------------------
# SETUP
# --------------------------------------------
st.set_page_config(page_title="AI Emergency Dispatch", page_icon="🚨", layout="wide")
nlp = spacy.load("en_core_web_sm")
tts = pyttsx3.init()
tts.setProperty('rate', 170)
from geopy.geocoders import Photon
geolocator = Photon(user_agent="ai_dispatch_system")

#geolocator = Nominatim(user_agent="ai_dispatch_system")

EMERGENCY_TYPES = [
    "Fire emergency",
    "Medical emergency",
    "Police emergency",
    "Traffic accident",
    "Natural disaster",
    "Crime in progress",
    "Rescue operation"
]

# --------------------------------------------
# LOAD LOCAL MODEL
# --------------------------------------------
@st.cache_resource
def load_local_model():
    model_name = "./distilbert-base-uncased-finetuned-sst-2-english"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_local_model()

# --------------------------------------------
# AI CLASSIFICATION (Offline)
# --------------------------------------------
def classify_emergency(text):
    text_lower = text.lower()
    if any(w in text_lower for w in ["fire", "burn", "smoke", "flames"]):
        category = "Fire emergency"
    elif any(w in text_lower for w in ["accident", "crash", "collision", "vehicle"]):
        category = "Traffic accident"
    elif any(w in text_lower for w in ["hurt", "injured", "sick", "unconscious", "bleeding"]):
        category = "Medical emergency"
    elif any(w in text_lower for w in ["robbery", "attack", "gun", "crime", "fight"]):
        category = "Police emergency"
    elif any(w in text_lower for w in ["earthquake", "flood", "storm", "landslide"]):
        category = "Natural disaster"
    else:
        category = "Rescue operation"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1).numpy()[0]
    confidence = max(probs)
    return category, confidence

# --------------------------------------------
# INFO EXTRACTION
# --------------------------------------------
def extract_details(text):
    doc = nlp(text)
    locations = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC", "FACILITY"]]
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    numbers = re.findall(r'\d+', text)
    urgency = "High" if any(w in text.lower() for w in ["urgent", "immediately", "injured", "fire", "help"]) else "Medium"

    return {
        "locations": locations or ["Unknown"],
        "persons": persons or ["Not specified"],
        "numbers": numbers or ["None"],
        "urgency": urgency
    }

# --------------------------------------------
# RECOMMEND ACTION
# --------------------------------------------
def recommend_action(emergency_type):
    actions = {
        "Fire emergency": "Notify Fire Department and nearby hospitals.",
        "Medical emergency": "Dispatch ambulance and alert hospital emergency staff.",
        "Police emergency": "Inform nearest police control room immediately.",
        "Traffic accident": "Send rescue and traffic management team.",
        "Natural disaster": "Activate local disaster management protocol.",
        "Rescue operation": "Send nearest rescue unit and coordinate via HQ."
    }
    return actions.get(emergency_type, "Alert central command for triage.")

# --------------------------------------------
# DISPATCH GENERATION
# --------------------------------------------
def generate_dispatch(emergency_type, details):
    time_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "timestamp": time_now,
        "type": emergency_type,
        "location": ', '.join(details['locations']),
        "urgency": details['urgency'],
        "persons": ', '.join(details['persons']),
        "numbers": ', '.join(details['numbers']),
        "recommended_action": recommend_action(emergency_type)
    }
    return summary

# --------------------------------------------
# MAP DISPLAY (OpenStreetMap)
# --------------------------------------------
def show_map(location_name):
    try:
        location = geolocator.geocode(location_name)
        if not location:
            st.warning("🌍 Could not find coordinates for the given location.")
            return None
        fmap = folium.Map(location=[location.latitude, location.longitude], zoom_start=14)
        folium.Marker([location.latitude, location.longitude],
                      popup=f"📍 {location_name}",
                      icon=folium.Icon(color="red", icon="info-sign")).add_to(fmap)
        st_folium(fmap, width=700, height=400)
        return (location.latitude, location.longitude)
    except Exception:
        st.warning("⚠️ Map unavailable (offline mode).")
        return None

# --------------------------------------------
# SPEECH FUNCTIONS
# --------------------------------------------
def listen_to_voice():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎙️ Speak your emergency message...")
        audio = r.listen(source, phrase_time_limit=8)
    try:
        text = r.recognize_google(audio)
        st.success(f"🗣️ You said: {text}")
        return text
    except Exception:
        st.error("⚠️ Could not recognize speech.")
        return None

def speak(text):
    tts.say(text)
    tts.runAndWait()

# --------------------------------------------
# LOGGING
# --------------------------------------------
LOG_FILE = "dispatch_log.json"

def save_log(entry):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            data = json.load(f)
    else:
        data = []
    data.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(data, f, indent=4)

def display_logs():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            logs = json.load(f)
        st.subheader("📜 Dispatch History")
        for entry in reversed(logs):
            st.markdown(f"""
            **🕓 {entry['timestamp']}**  
            🚨 **Type:** {entry['type']}  
            📍 **Location:** {entry['location']}  
            ⚠️ **Urgency:** {entry['urgency']}  
            🧭 **Action:** {entry['recommended_action']}  
            ---""")
    else:
        st.info("No previous dispatch logs found.")

# --------------------------------------------
# DISPATCHER CHAT SIMULATION
# --------------------------------------------
def dispatcher_chat(input_text, history):
    """Simulate a dispatcher conversation based on user input."""
    responses = [
        ("fire", "Understood, we're alerting the fire department. How many people are affected?"),
        ("accident", "Copy that, rescue team en route. Are there any injuries?"),
        ("injured", "Ambulance dispatched. Please stay calm and provide the exact location."),
        ("robbery", "Police unit notified. Are you in a safe location right now?"),
        ("flood", "Rescue boats are being deployed. Stay on high ground."),
        ("earthquake", "Rescue operations are underway. Stay in open space."),
        ("unknown", "Can you provide more details about the situation?")
    ]

    reply = "Dispatcher: Could you please clarify what happened?"
    for key, val in responses:
        if key in input_text.lower():
            reply = "Dispatcher: " + val
            break

    history.append({"user": input_text, "bot": reply})
    return history

# --------------------------------------------
# PROCESS EMERGENCY REPORT
# --------------------------------------------
def process_emergency(input_text, chat_history):
    emergency_type, confidence = classify_emergency(input_text)
    details = extract_details(input_text)
    summary = generate_dispatch(emergency_type, details)

    color = "🔴" if details['urgency'] == "High" else "🟡"
    st.subheader(f"{color} Detected: {emergency_type} ({confidence*100:.1f}% confidence)")
    st.json(details)

    st.markdown("### 📦 Dispatch Summary")
    st.json(summary)

    if details['locations'][0] != "Unknown":
        st.markdown("### 🗺️ Location Map")
        show_map(details['locations'][0])

    speak(f"{details['urgency']} {emergency_type} detected. Action: {summary['recommended_action']}")
    save_log(summary)

    # Update dispatcher chat
    chat_history = dispatcher_chat(input_text, chat_history)
    return chat_history

# --------------------------------------------
# STREAMLIT INTERFACE
# --------------------------------------------
def main():
    st.title("🚨 AI Emergency Dispatch Assistant")
    st.markdown("#### Realistic Emergency Dispatcher Simulation")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col1, col2 = st.columns(2)

    with col1:
        mode = st.radio("Input Mode", ["🎤 Voice Input", "⌨️ Text Input"])
        if mode == "🎤 Voice Input":
            if st.button("🎧 Start Listening"):
                input_text = listen_to_voice()
                if input_text:
                    st.session_state.chat_history = process_emergency(input_text, st.session_state.chat_history)
        else:
            text_input = st.text_area("Enter the emergency message:")
            if st.button("🚀 Analyze / Send"):
                if text_input.strip():
                    st.session_state.chat_history = process_emergency(text_input, st.session_state.chat_history)
                else:
                    st.warning("Please enter a message.")

        # Dispatcher Chat
        st.markdown("### 💬 Dispatcher Chat")
        for msg in st.session_state.chat_history:
            st.markdown(f"👤 **You:** {msg['user']}")
            st.markdown(f"🧑‍✈️ **{msg['bot']}**")
            st.markdown("---")

    with col2:
        display_logs()

if __name__ == "__main__":
    main()
