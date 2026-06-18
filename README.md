# 🎤 NVIDIA Voice AI Coding Tutor

An interactive, high-performance, **voice-to-voice** coding assistant that transcribes spoken questions, processes them with state-of-the-art LLMs, and synthesizes natural audio responses. Powered by **NVIDIA GPU-accelerated cloud services** and local AI pipelines.

---

## 🌟 Key Features

*   **🗣️ Seamless Voice-to-Voice Loop**: Complete hands-free conversational flow: speak your coding questions and hear the explanation spoken back to you instantly.
*   **🧠 NVIDIA-Powered Reasoning**: Leverages `meta/llama-3.3-70b-instruct` hosted on NVIDIA GPU services for ultra-high-quality answers, architecture discussions, and coding guidance.
*   **🎙️ Local ASR (Speech-to-Text)**: Local, low-latency transcription using OpenAI's **Whisper-tiny** running on PyTorch.
*   **🔊 Intelligent Text-to-Speech (TTS)**: Realistic audio feedback using high-fidelity Microsoft Edge neural voices (`en-US-GuyNeural`).
*   **🧹 Smart Speech Preprocessing**: A custom text parser strips markdown elements, code blocks, and formatting out of the speech queue, preventing the TTS from spelling out raw syntax or backticks.
*   **💻 Cyber-Dark Glassmorphic UI**: A highly premium visual interface featuring a glassmorphic dark theme, neon green highlights, and sleek responsive layout panels built using **Gradio 6**.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[User Microphone] -->|Raw Audio| B[Local Audio Normalization]
    B -->|PyTorch Waveform| C[Whisper ASR Pipeline]
    C -->|Transcribed Question| D[NVIDIA NIM Cloud Endpoints]
    D -->|Llama-3.3-70b-Instruct| E[Markdown Code Output]
    E -->|Cleaned Text Queue| F[Edge Neural TTS Engine]
    F -->|Synthesized MP3| G[Autoplay Audio Output]
    E -->|Formatted Markdown| H[Interactive Chatbot UI]
```

---

## 🛠️ Technology Stack

*   **UI Framework**: Gradio 6.19+ (featuring advanced CSS styling and dynamic audio output controllers)
*   **Speech-to-Text**: Hugging Face Transformers (`Whisper-tiny`)
*   **LLM API**: OpenAI SDK connecting to `integrate.api.nvidia.com`
*   **LLM Model**: `meta/llama-3.3-70b-instruct` (optimized with NVIDIA TensorRT-LLM)
*   **Text-to-Speech**: `edge-tts` (asynchronous neural synthesis)
*   **Backend**: Python 3.12, PyTorch, NumPy, SoundFile

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ and an active NVIDIA Developer account with an API key.

### 2. Installation
Clone this repository and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root directory (or rename `.env.example`):
```env
NVIDIA_API_KEY=your_nvapi_key_here
```

### 4. Running the Application
Launch the Gradio interface:
```bash
python app.py
```
After launching, open the local URL (`http://127.0.0.1:7861`) or the temporary public Gradio share link printed in the terminal.

---

## 📋 Folder Structure

```
├── app.py                # Core Gradio application & processing pipeline
├── requirements.txt      # Python dependencies
├── .env                  # Configuration (API keys)
├── temp_audio/           # Runtime temporary folder for generated speech MP3s
└── README.md             # Project documentation
```

---

## 🗺️ Roadmap & Optimizations

*   [ ] **Hands-free VAD (Voice Activity Detection)**: Integrate Silero VAD to automatically detect user pause and trigger responses without clicking.
*   [ ] **NVIDIA Riva SDK integration**: Migrate to a local Docker-based Riva container for sub-50ms enterprise-grade ASR and TTS.
*   [ ] **Audio Streaming**: Stream audio chunks concurrently as the LLM generates tokens, reducing Time-To-First-Audio to under 300ms.

---

> [!NOTE]
> This application handles audio normalization automatically, eliminating background white noise prior to transcription to optimize Whisper pipeline performance.

> [!WARNING]
> Please do not share or commit your `.env` files. Your NVIDIA Developer API keys have rate limits and credit balance allowances.
