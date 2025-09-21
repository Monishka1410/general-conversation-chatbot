🧠 General Conversation Chatbot (Colab Optimized)

This project implements a general-purpose conversational AI chatbot optimized for Google Colab with T4 GPU.
It leverages Hugging Face models (LLaMA, Mistral, Zephyr, DialoGPT) with quantization (BitsAndBytes) and LoRA fine-tuning to create an efficient, memory-friendly, high-quality chatbot. However, for best results use LLaMa model.

✨ Features

🔹 Loads the best conversational model available (LLaMA, Mistral, Zephyr, or DialoGPT).

🔹 Optimized for T4 GPU using 4-bit quantization & memory management.

🔹 Supports custom fine-tuning with Alpaca dataset (3K examples).

🔹 Includes LoRA-based conversational training.

🔹 Interactive chat interface with commands (clear, long, short, quit).

🔹 Works directly in Colab with GPU monitoring utilities.

🚀 Getting Started
1. Clone Repository
git clone https://github.com/Monishka1410/chatbot-project.git
cd general-conversation-chatbot

2. Open in Google Colab

Since this project is optimized for Colab GPU (T4), open the notebook directly:

📦 Installation

Inside Colab, required libraries are installed automatically at the top of the notebook:

!pip install -q accelerate peft bitsandbytes transformers datasets trl
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

🛠 Usage

Run the notebook cells in order. At the end, you’ll get two options:

Train a custom conversational chatbot

Uses Alpaca dataset (3K examples)

Fine-tunes with LoRA for improved dialogue

Quick start chatbot (no training)

Loads pre-trained LLaMA/Mistral/Zephyr models

Start the chatbot:

start_general_chatbot()

🧩 Project Structure
📂 general-conversation-chatbot/
 ├── Chatbot.ipynb        # Main Colab notebook
 ├── README.md            # Project overview
 ├── .gitignore           # Ignore env/outputs
 └── requirements.txt     # (Optional) library list

⚡ Example Interaction
🤖 GENERAL CONVERSATION CHATBOT
Model: meta-llama/Llama-3.2-3B-Instruct
Type 'quit' to exit, 'clear' to reset GPU

👤 You: Tell me a fun fact about space
🤖 Assistant: Did you know that a day on Venus is longer than a year on Venus? 

📌 Future Improvements

Add Gradio UI for web-based chat

Support for multi-turn memory

Export fine-tuned models to Hugging Face Hub

📜 License

MIT License. Free to use, modify, and share.

