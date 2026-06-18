import gradio as gr
import os
import re
import uuid
import asyncio
import numpy as np
import torch
from dotenv import load_dotenv
from openai import OpenAI
from transformers import pipeline
import edge_tts

load_dotenv()

# ====================== CONFIG ======================
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# Whisper - in-memory processing
transcriber = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny",
    device="cuda" if torch.cuda.is_available() else "cpu",
)

SYSTEM_PROMPT = (
    "You are a friendly, patient NVIDIA-powered coding tutor. Explain concepts clearly "
    "with simple examples and code snippets when helpful. Keep explanations concise "
    "and developer-friendly so they are suitable for speech synthesis."
)

# ====================== TTS HELPER ======================
def clean_text_for_tts(text):
    # 1. Replace markdown code blocks with a brief spoken placeholder
    clean_text = re.sub(r'```[\s\S]*?```', ' [I have displayed the code on your screen] ', text)
    
    # 2. Remove inline code backticks but keep the code
    clean_text = re.sub(r'`([^`]+)`', r'\1', clean_text)
    
    # 3. Remove other common markdown styling like bold/italic asterisks or underscores
    clean_text = re.sub(r'\*+', '', clean_text)
    clean_text = re.sub(r'_+', '', clean_text)
    
    # 4. Remove headings formatting (hashes)
    clean_text = re.sub(r'#+\s+', '', clean_text)
    
    # 5. Clean markdown links: [text](url) -> text
    clean_text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', clean_text)
    
    # 6. Normalize whitespace
    clean_text = re.sub(r'\s+', ' ', clean_text)
    
    return clean_text.strip()

def text_to_speech(text, output_path):
    clean_text = clean_text_for_tts(text)
    if not clean_text:
        return None
    
    async def _synthesize():
        # Using a high-quality Microsoft Edge neural voice
        communicate = edge_tts.Communicate(clean_text, "en-US-GuyNeural")
        await communicate.save(output_path)

    asyncio.run(_synthesize())
    return output_path

def cleanup_temp_files():
    try:
        if os.path.exists("temp_audio"):
            for f in os.listdir("temp_audio"):
                file_path = os.path.join("temp_audio", f)
                if os.path.isfile(file_path) and f.endswith(".mp3"):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
    except Exception as e:
        print(f"Cleanup error: {e}")

# ====================== CORE FUNCTION ======================
def voice_tutor(audio, history):
    if audio is None:
        return history or [], None, None

    sr, audio_data = audio

    # Normalize
    audio_data = audio_data.astype(np.float32)
    audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-8)

    # In-memory transcription (bypasses ffmpeg file issues)
    try:
        if len(audio_data.shape) == 1:
            audio_data = audio_data.reshape(1, -1)
        
        result = transcriber(
            {"raw": audio_data[0], "sampling_rate": sr},
            return_timestamps=False
        )
        text = result["text"].strip()
    except Exception as e:
        text = f"Transcription failed: {str(e)[:100]}"

    print(f"👤 You said: {text}")

    if not text:
        return history or [], None, None

    # Llama-3.3-70b response via NVIDIA API
    try:
        response = client.chat.completions.create(
            model="meta/llama-3.3-70b-instruct",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ],
            temperature=0.7,
            max_tokens=768,
            top_p=0.9
        )
        reply = response.choices[0].message.content
    except Exception as e:
        reply = f"NVIDIA API Error: {str(e)[:150]}"

    # Clean up old audio files
    cleanup_temp_files()

    # Synthesize speech
    os.makedirs("temp_audio", exist_ok=True)
    audio_filename = f"response_{uuid.uuid4().hex}.mp3"
    audio_path = os.path.join("temp_audio", audio_filename)
    
    try:
        text_to_speech(reply, audio_path)
    except Exception as e:
        print(f"TTS Error: {e}")
        audio_path = None

    # Update history - Gradio 6+ compatible format
    if history is None:
        history = []
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})

    # Returns: chatbot history, clears audio_input, sets audio_output
    return history, None, audio_path


# ====================== CUSTOM THEME & CSS ======================
# Custom theme CSS for the ultimate premium cyber-dark Nvidia vibe
CUSTOM_CSS = """
/* Body background styling */
.gradio-container {
    background-color: #0b0c10 !important;
    background-image: radial-gradient(circle at top right, rgba(118, 185, 0, 0.1), transparent 40%),
                      radial-gradient(circle at bottom left, rgba(118, 185, 0, 0.05), transparent 45%) !important;
    color: #f1f2f6 !important;
    font-family: 'Outfit', 'Inter', system-ui, sans-serif !important;
    max-width: 900px !important;
    margin: 40px auto !important;
    padding: 30px !important;
    border-radius: 24px !important;
    border: 1px solid rgba(118, 185, 0, 0.15) !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6) !important;
}

/* Header container styling */
#header-title {
    text-align: center;
    margin-bottom: 30px;
}

#header-title h1 {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
    margin-bottom: 10px;
    background: linear-gradient(135deg, #ffffff 40%, #76b900 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 4px 12px rgba(118, 185, 0, 0.1);
}

#header-title p {
    color: #8f9cae;
    font-size: 1.1rem;
    font-weight: 400;
}

/* Chatbot styling */
#chatbot-box {
    background: rgba(18, 20, 26, 0.85) !important;
    border: 1px solid rgba(118, 185, 0, 0.25) !important;
    border-radius: 20px !important;
    padding: 15px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.5) !important;
}

/* Adjust chatbot message appearance */
.message {
    border-radius: 16px !important;
    padding: 14px 18px !important;
    font-size: 1.05rem !important;
    line-height: 1.6 !important;
    margin-bottom: 12px !important;
}

.message.user {
    background: linear-gradient(135deg, #1f242e, #181c25) !important;
    border-right: 4px solid #76b900 !important;
    border-left: none !important;
    border-radius: 16px 16px 0 16px !important;
    align-self: flex-end !important;
}

.message.assistant {
    background: linear-gradient(135deg, #131720, #0c0e14) !important;
    border-left: 4px solid #76b900 !important;
    border-radius: 16px 16px 16px 0 !important;
    align-self: flex-start !important;
}

/* Custom styling for standard input/audio panel */
#audio-box {
    background: rgba(18, 20, 26, 0.9) !important;
    border: 2px dashed rgba(118, 185, 0, 0.2) !important;
    border-radius: 18px !important;
    padding: 20px !important;
    transition: all 0.3s ease !important;
}

#audio-box:hover {
    border-color: #76b900 !important;
    box-shadow: 0 0 20px rgba(118, 185, 0, 0.15) !important;
}

/* Waveform styling helper overrides */
.waveform-container {
    filter: drop-shadow(0 0 8px rgba(118, 185, 0, 0.4)) !important;
}

/* Sub-text tips styling */
#tips-text {
    font-size: 0.9rem;
    color: #5f6e80;
    text-align: center;
    margin-top: 15px;
}
"""

with gr.Blocks(title="Voice AI Coding Tutor") as demo:
    with gr.Column(elem_id="header-title"):
        gr.Markdown("# 🎤 NVIDIA Voice AI Coding Tutor")
        gr.Markdown("Transform your voice commands into coding wisdom. Powered by **Llama-3.3-70b** on NVIDIA GPUs & **Whisper**.")

    chatbot = gr.Chatbot(height=580, label="Tutor Chat", elem_id="chatbot-box")
    
    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone"],
            type="numpy",
            label="🎙️ Speak: Hold to record → Release to send",
            waveform_options={"waveform_color": "#76b900"},
            elem_id="audio-box"
        )
        
    # Hidden audio player for assistant's voice playback
    audio_output = gr.Audio(interactive=False, autoplay=True, visible=False)

    # When audio is recorded, trigger tutor, update chatbot, reset audio input, play output audio
    audio_input.change(
        fn=voice_tutor,
        inputs=[audio_input, chatbot],
        outputs=[chatbot, audio_input, audio_output]
    )

    with gr.Column(elem_id="tips-text"):
        gr.Markdown("💡 *Tip: Speak clearly. Try: 'Explain the difference between CUDA threads and blocks' or 'Write a binary search in Python'.*")

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True, css=CUSTOM_CSS, theme=gr.themes.Default())