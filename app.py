import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import numpy as np
import json

# Load resources and interventions
with open('resources.json', 'r') as f:
    RESOURCES = json.load(f)

with open('interventions.json', 'r') as f:
    INTERVENTIONS = json.load(f)

# Initialize model and tokenizer (in production, this would load a fine-tuned model)
ZS_MODEL = "facebook/bart-large-mnli"
classifier = pipeline("zero-shot-classification", model=ZS_MODEL)

# Map numeric predictions to labels
DISTRESS_LEVELS = [
    "Low Stress",
    "Moderate Anxiety",
    "High Distress",
    "Immediate Crisis"
]

CRISIS_KEYWORDS = [
    "kill myself", "suicide", "end my life", "want to die", "i plan to die",
    "hurt myself", "self harm", "cut myself", "overdose", "take my life",
    "kill myself tonight", "i can't go on", "no reason to live"
]

def predict_distress(text):
    """Predict the distress level from text input."""
    # Crisis keyword override (conservative safety uplift)
    lowered = text.lower()
    if any(kw in lowered for kw in CRISIS_KEYWORDS):
        return 3, [0.0, 0.0, 0.05, 0.95]
    labels = DISTRESS_LEVELS
    result = classifier(text, candidate_labels=labels, hypothesis_template="This text indicates {label}.")
    # Map back to our fixed order
    scores_map = {label: score for label, score in zip(result["labels"], result["scores"])}
    ordered_scores = [scores_map.get(l, 0.0) for l in labels]
    predicted_class = int(np.argmax(ordered_scores))
    return predicted_class, ordered_scores

def get_intervention(level):
    """Get a random intervention for the given distress level."""
    return np.random.choice(INTERVENTIONS[str(level)])

def get_resource(level):
    """Get the most relevant resource for the distress level."""
    return RESOURCES[str(level)]

def main():
    st.title("CGC Student Support Assistant")
    st.write("A confidential space to share what's on your mind. Your well-being matters to us.")
    
    # User input
    user_input = st.text_area("How are you feeling today? You can share as much or as little as you'd like.", 
                            height=150)
    
    if st.button("Get Support"):
        if user_input.strip() == "":
            st.warning("Please share how you're feeling before submitting.")
            return
            
        with st.spinner("Analyzing your message..."):
            # Get prediction
            predicted_class, probabilities = predict_distress(user_input)
            
            # Get intervention and resource
            intervention = get_intervention(predicted_class)
            resource = get_resource(predicted_class)
            
            # Display results
            st.subheader("We're here to help")
            
            # Show distress level with color coding
            colors = {
                0: "green",
                1: "blue",
                2: "orange",
                3: "red"
            }
            st.markdown(f"### Distress Level: :{colors[predicted_class]}[{DISTRESS_LEVELS[predicted_class]}]", 
                      unsafe_allow_html=True)
            st.caption(f"Confidence: {probabilities[predicted_class]:.2f}")
            
            # Show intervention
            st.markdown("### Quick Support Activity")
            st.write(intervention)
            
            # Show resource
            st.markdown("### Recommended Resource")
            st.markdown(f"**{resource['name']}**")
            st.write(resource['description'])
            st.markdown(f"*Contact:* {resource['contact']}")
            
            # Special handling for crisis situations
            if predicted_class == 3:  # Immediate Crisis
                st.error("⚠️ **Immediate Assistance Recommended** ⚠️")
                st.write("Please consider reaching out to emergency services or the crisis hotline immediately.")
                st.markdown("### 🚨 Emergency Contact: 911 or your local crisis hotline")
                
            # Add feedback mechanism
            st.markdown("---")
            st.write("Was this response helpful?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("👍 Helpful"):
                    st.success("Thank you for your feedback!")
            with col2:
                if st.button("👎 Not Helpful"):
                    st.warning("We're sorry to hear that. A counselor will reach out to you shortly.")

if __name__ == "__main__":
    main()
