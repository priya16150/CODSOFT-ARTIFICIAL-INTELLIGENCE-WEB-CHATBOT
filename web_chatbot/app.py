import os
import tempfile
from flask import Flask, render_template, request, jsonify, send_file
import google.generativeai as genai
from groq import Groq
from gtts import gTTS
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GROQ_API_KEY:
    print("❌ GROQ_API_KEY not found in .env file")
else:
    print("✅ Groq API key loaded")

if not GEMINI_API_KEY:
    print("❌ GEMINI_API_KEY not found in .env file")
else:
    print("✅ Gemini API key loaded")

app = Flask(__name__)

# ---------- GROQ CLIENT ----------
groq_client = Groq(api_key=GROQ_API_KEY)

# ---------- GEMINI CONFIGURATION ----------
genai.configure(api_key=GEMINI_API_KEY)

# Lower temperature = less creativity, no hallucinations
generation_config = {
    "temperature": 0.3,
    "max_output_tokens": 256,
    "top_p": 0.9,
    "top_k": 40,
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

# Choose a working model from your earlier list
MODEL_NAME = "models/gemini-2.5-flash"  # or "models/gemini-2.0-flash"

try:
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=generation_config,
        safety_settings=safety_settings
    )
    # Quick test to confirm
    test_response = model.generate_content("Hi")
    if test_response and test_response.text:
        print(f"✅ Gemini model {MODEL_NAME} ready")
    else:
        raise Exception("Empty test response")
except Exception as e:
    print(f"⚠️ {MODEL_NAME} failed: {e}")
    # Fallback
    model = genai.GenerativeModel(
        model_name="models/gemini-2.0-flash",
        generation_config=generation_config,
        safety_settings=safety_settings
    )
    print("✅ Using fallback: models/gemini-2.0-flash")

# ---------- HELPER FUNCTIONS ----------
def is_tamil(text):
    """Check if text contains Tamil Unicode characters"""
    tamil_range = range(0x0B80, 0x0BFF)
    return any(ord(c) in tamil_range for c in text)

# ---------- ROUTES ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Detect language
    if is_tamil(user_message):
        language = "Tamil"
        system_instruction = (
            "You are a helpful assistant. "
            "Never sing, never write poems or songs. "
            "Never respond in any language other than Tamil. "
            "Reply concisely (1-2 sentences) in Tamil script. "
            "Do not add extra formatting, jokes, or unnecessary text.\n\n"
        )
    else:
        language = "English"
        system_instruction = (
            "You are a helpful assistant. "
            "Never sing, never write poems or songs. "
            "Never respond in any language other than English. "
            "Reply concisely (1-2 sentences) in plain English. "
            "Do not add extra formatting, jokes, or unnecessary text.\n\n"
        )

    full_prompt = f"{system_instruction}User: {user_message}\nAssistant:"

    try:
        response = model.generate_content(full_prompt)
        reply = response.text.strip() if response.text else "Sorry, I couldn't respond."
        
        # Final safety: remove any leftover unusual characters
        reply = reply.replace('*', '').replace('#', '').strip()
        
        return jsonify({"reply": reply})
    except Exception as e:
        print(f"Gemini error: {e}")
        return jsonify({"reply": "Sorry, I'm having trouble right now."}), 200

@app.route("/transcribe", methods=["POST"])
def transcribe():
    """Convert speech to text using Groq Whisper (supports Tamil)"""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400
    
    audio_file = request.files["audio"]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            # Use 'whisper-large-v3-turbo' – works with Tamil
            transcript = groq_client.audio.transcriptions.create(
                file=(tmp_path, f.read()),
                model="whisper-large-v3-turbo",
                response_format="text",
                language="ta"  # Explicitly set to Tamil (remove if you want auto)
            )
        os.unlink(tmp_path)
        return jsonify({"text": transcript})
    except Exception as e:
        os.unlink(tmp_path)
        print(f"Whisper error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/synthesize", methods=["POST"])
def synthesize():
    """Text to speech – Tamil or English"""
    data = request.json
    text = data.get("text", "")
    
    # Auto-detect language for TTS
    if is_tamil(text):
        lang = "ta"
    else:
        lang = "en"
    
    if not text:
        return jsonify({"error": "No text"}), 400
    
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name
        return send_file(tmp_path, mimetype="audio/mpeg")
    except Exception as e:
        print(f"TTS error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)