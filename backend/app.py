import os
import json
import base64
import uuid
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from openai import OpenAI
from flask_cors import CORS

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

app = Flask(__name__)
CORS(app)

# Temporary memory (perfect for college project)
sessions = {}


@app.route("/")
def home():
    return "✅ AI Gadget Repair Backend Running"


# ============================================
# ✅ STEP 1 — USER DESCRIBES PROBLEM
# ============================================

@app.route("/describe", methods=["POST"])
def describe_issue():

    try:
        user_text = request.json.get("description")

        session_id = str(uuid.uuid4())

        system_prompt = f"""
You are an expert electronic repair technician.

User problem:
"{user_text}"

Your job:

1. Understand the likely cause.
2. Ask for SPECIFIC photos that will help diagnose accurately.

DO NOT diagnose yet.

Return ONLY JSON:

{{
 "session_id": "{session_id}",
 "what_ai_thinks": "",
 "photos_to_upload": ["", "", ""]
}}
"""

        completion = client.chat.completions.create(
            model="google/gemma-3-4b-it:free",
            temperature=0.3,
            messages=[{"role": "user", "content": system_prompt}],
            max_tokens=500
        )

        ai_text = completion.choices[0].message.content

        # ✅ SAFE JSON PARSE
        try:
            start = ai_text.find("{")
            end = ai_text.rfind("}") + 1
            clean_json = ai_text[start:end]

            result = json.loads(clean_json)

        except Exception:
            print("AI RESPONSE ERROR:", ai_text)

            result = {
                "session_id": session_id,
                "what_ai_thinks": "Upload front view, rear panel, wiring, and control display.",
                "photos_to_upload": [
                    "Front view",
                    "Back panel",
                    "Control panel"
                ]
            }

        # ✅ SAVE SESSION MEMORY
        sessions[session_id] = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": ai_text}
        ]

        return jsonify(result)

    except Exception as e:
        print("🔥 DESCRIBE ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


# ============================================
# ✅ STEP 2 — IMAGE ANALYSIS WITH MEMORY
# ============================================

@app.route("/analyze", methods=["POST"])
def analyze():

    try:
        session_id = request.form.get("session_id")

        if session_id not in sessions:
            return jsonify({"error": "Invalid session"}), 400

        file = request.files["image"]
        image_bytes = file.read()

        base64_image = base64.b64encode(image_bytes).decode("utf-8")

        prompt = """
You are a senior electronic repair technician.

Analyze the image AND previous conversation.

Return ONLY JSON:

{
 "device":"",
 "issue":"",
 "severity":"",
 "can_user_fix":"",
 "repair_steps":[],
 "reason_if_not_fixable":"",
 "estimated_cost":"Give cost ONLY in Indian Rupees (₹)",
 "safety_advice":""
}
"""

        messages = sessions[session_id] + [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]

        completion = client.chat.completions.create(
            model="nvidia/nemotron-nano-12b-v2-vl:free",
            temperature=0.2,
            messages=messages,
            max_tokens=1200
        )

        ai_text = completion.choices[0].message.content

        # ✅ SAFE JSON
        try:
            start = ai_text.find("{")
            end = ai_text.rfind("}") + 1
            clean_json = ai_text[start:end]

            result = json.loads(clean_json)

        except Exception:
            print("VISION JSON ERROR:", ai_text)

            result = {
                "issue": "AI formatting error",
                "repair_steps": [],
                "estimated_cost": "₹0"
            }

        sessions[session_id].append(
            {"role": "assistant", "content": ai_text}
        )

        return jsonify(result)

    except Exception as e:
        print("🔥 ANALYZE ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


# ============================================
# ✅ STEP 3 — LIVE CHAT
# ============================================

@app.route("/chat", methods=["POST"])
def chat():

    try:
        data = request.json
        session_id = data.get("session_id")
        message = data.get("message")

        if session_id not in sessions:
            return jsonify({"error": "Invalid session"}), 400

        sessions[session_id].append(
            {"role": "user", "content": message}
        )

        completion = client.chat.completions.create(
            model="google/gemma-3-4b-it:free",
            messages=sessions[session_id],
            temperature=0.4,
            max_tokens=600
        )

        reply = completion.choices[0].message.content

        sessions[session_id].append(
            {"role": "assistant", "content": reply}
        )

        return jsonify({"reply": reply})

    except Exception as e:
        print("🔥 CHAT ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
