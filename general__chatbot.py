# GENERIC HIGH-QUALITY CHATBOT - T4 GPU Optimized
# Focus: Best conversational AI for general topics
# Converted for PyCharm/Local Environment

# ================================
# PART 1: INSTALLATION & SETUP
# ================================

import os
import torch
import json
import gc
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import pandas as pd


# For local environment, you can set your Hugging Face token here or via environment variable
# os.environ['HF_TOKEN'] = 'your_token_here'  # Uncomment and add your token if needed

# For local login to Hugging Face Hub (run this once)
# from huggingface_hub import login
# login()  # This will prompt for your token


# ================================
# PART 2: ENHANCED MEMORY MANAGEMENT
# ================================

def cleanup_memory():
    """Enhanced memory cleanup for T4"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()
    gc.collect()
    print("🧹 Memory cleaned")


def check_gpu_memory():
    """Enhanced GPU memory status check"""
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        allocated = torch.cuda.memory_allocated(0) / 1e9
        cached = torch.cuda.memory_reserved(0) / 1e9
        free = total - allocated
        print(f"💾 GPU Memory:")
        print(f"   Total: {total:.1f}GB")
        print(f"   Allocated: {allocated:.1f}GB")
        print(f"   Cached: {cached:.1f}GB")
        print(f"   Free: {free:.1f}GB")
        return free
    else:
        print("❌ No GPU available")
        return 0


# ================================
# PART 3: BEST MODELS FOR GENERAL CONVERSATION
# ================================

def setup_best_conversational_model():
    """Setup the best model for general conversation on T4"""

    cleanup_memory()

    # Best models for general conversation (in order of preference)
    best_models = [
        "meta-llama/Llama-3.2-3B-Instruct",  # Best for conversation
        "microsoft/DialoGPT-large",  # Trained specifically for dialogue
        "meta-llama/Llama-3.2-1B-Instruct",  # Smaller Llama alternative
        "mistralai/Mistral-7B-Instruct-v0.1",  # Your original preference
        "HuggingFaceH4/zephyr-7b-beta",  # Excellent for chat
    ]

    for model_name in best_models:
        try:
            print(f"🚀 Loading {model_name} for best conversation quality...")

            # T4-optimized configuration
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True
            )

            # Load tokenizer with proper configuration
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"  # Important for generation

            # Load model with T4 optimization
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                max_memory={0: "14GB", "cpu": "20GB"}
            )

            print(f"✅ SUCCESS! Loaded {model_name}")
            check_gpu_memory()
            return model, tokenizer, model_name

        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
            cleanup_memory()
            continue

    print("❌ All preferred models failed!")
    return None, None, None


# ================================
# PART 4: CONVERSATION-FOCUSED DATASET
# ================================

def prepare_conversation_dataset(tokenizer, model_name):
    """Prepare dataset focused on conversational ability"""

    print("📊 Loading conversation-focused training data...")

    # Load Alpaca for instruction following
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    alpaca_df = alpaca.to_pandas()[:3000]  # 3K best examples

    print(f"📈 Using {len(alpaca_df)} Alpaca examples for conversation training")

    # Format for conversation
    def format_conversation(row):
        instruction = row['instruction']
        input_text = row['input'] if row['input'] else ""
        output = row['output']

        # Use model-appropriate format
        if "llama" in model_name.lower():
            if input_text:
                text = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{instruction}\n{input_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n{output}<|eot_id|>"
            else:
                text = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n{output}<|eot_id|>"
        elif "zephyr" in model_name.lower():
            if input_text:
                text = f"<|user|>\n{instruction}\n{input_text}<|end|>\n<|assistant|>\n{output}<|end|>"
            else:
                text = f"<|user|>\n{instruction}<|end|>\n<|assistant|>\n{output}<|end|>"
        else:
            # Generic conversation format
            if input_text:
                text = f"User: {instruction}\n{input_text}\n\nAssistant: {output}"
            else:
                text = f"User: {instruction}\n\nAssistant: {output}"

        return text

    alpaca_df['text'] = alpaca_df.apply(format_conversation, axis=1)

    # Convert to dataset
    conversation_dataset = Dataset.from_pandas(alpaca_df[['text']])

    print(f"✅ Conversation dataset ready: {len(conversation_dataset)} examples")
    return conversation_dataset


# ================================
# PART 5: CONVERSATIONAL TRAINING
# ================================

def train_conversational_chatbot():
    """Train a chatbot optimized for general conversation"""

    print("🚀 TRAINING CONVERSATIONAL CHATBOT")

    # Setup best conversational model
    model, tokenizer, model_name = setup_best_conversational_model()

    if model is None:
        print("❌ Could not load any conversational model!")
        return None, None

    print(f"✅ Training with: {model_name}")

    # Prepare conversation dataset
    dataset = prepare_conversation_dataset(tokenizer, model_name)

    # Optimal LoRA for conversation
    if "llama" in model_name.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif "mistral" in model_name.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "dialogpt" in model_name.lower():
        target_modules = ["c_attn", "c_proj"]
    else:
        target_modules = ["q_proj", "v_proj"]

    peft_config = LoraConfig(
        r=16,  # Good balance of quality vs efficiency
        lora_alpha=32,  # Higher learning rate
        lora_dropout=0.05,  # Low dropout for better retention
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )

    # Prepare model for training
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)

    # Show training parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"📈 Training {trainable_params:,} parameters ({100 * trainable_params / all_params:.2f}%)")

    # Training configuration optimized for conversation
    training_args = TrainingArguments(
        output_dir="./conversational-chatbot",
        per_device_train_batch_size=1,  # T4 constraint
        gradient_accumulation_steps=8,  # Effective batch size 8
        num_train_epochs=1,  # One solid epoch
        learning_rate=2e-4,  # Good learning rate
        fp16=True,  # Memory optimization
        logging_steps=50,
        save_strategy="steps",
        save_steps=400,
        optim="paged_adamw_8bit",  # Memory efficient
        lr_scheduler_type="cosine",  # Smooth learning
        warmup_ratio=0.1,  # Gradual warmup
        max_steps=600,  # Quality training steps
        dataloader_drop_last=True,
        report_to=None,
        remove_unused_columns=False,
    )

    # Fixed SFTTrainer for new API
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
        max_seq_length=512,
        packing=False,
    )

    print("🚀 Starting conversational training...")
    print("📈 This will create a chatbot optimized for general topics!")

    trainer.train()

    print("💾 Saving conversational model...")
    trainer.save_model()
    tokenizer.save_pretrained("./conversational-chatbot")

    print("✅ Conversational chatbot trained!")
    return model, tokenizer


# ================================
# PART 6: FIXED CHATBOT CLASS
# ================================

class GeneralChatbot:
    def __init__(self, model_path="./conversational-chatbot"):
        self.model_path = model_path
        self.model_name = None
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        """Load the best available model for conversation"""

        if os.path.exists(self.model_path):
            print("📂 Loading your trained conversational model...")
            try:
                from peft import AutoPeftModelForCausalLM

                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    padding_side="left"
                )

                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                self.model = AutoPeftModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )

                print("✅ Trained conversational model loaded!")
                self.model_name = "Custom Conversational Model"
                return

            except Exception as e:
                print(f"⚠️ Error loading trained model: {e}")

        # Load best base model for conversation
        print("📂 Loading best base model for conversation...")
        model, tokenizer, model_name = setup_best_conversational_model()

        if model is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.model_name = model_name
            print("✅ Base conversational model loaded!")
        else:
            print("❌ Could not load any model!")

    def generate_response(self, user_input, max_new_tokens=400, temperature=0.7):
        """Generate response with proper formatting and no truncation"""
        if self.model is None or self.tokenizer is None:
            return "❌ Model not loaded properly. Please restart the chatbot."

        try:
            # Simpler prompt format that works better
            if self.model_name and "llama" in self.model_name.lower():
                prompt = f"User: {user_input}\nAssistant:"
            else:
                prompt = f"User: {user_input}\nAssistant:"

            # Tokenize with attention mask handling
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=400,
                padding=False
            )
            inputs = inputs.to(self.model.device)

            # Generate with better parameters for complete responses
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=20,  # Ensure minimum response length
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=40,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True
                )

            # Decode and extract response properly
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Simple extraction - everything after "Assistant:"
            if "Assistant:" in full_response:
                response = full_response.split("Assistant:")[-1].strip()
            else:
                # Fallback - take everything after the prompt
                response = full_response[len(prompt):].strip()

            # Clean up response
            # Remove any subsequent "User:" prompts
            if "\nUser:" in response:
                response = response.split("\nUser:")[0].strip()
            if "\n\nUser:" in response:
                response = response.split("\n\nUser:")[0].strip()

            # Remove incomplete sentences at the end
            sentences = response.split('. ')
            if len(sentences) > 1 and not sentences[-1].endswith('.') and not sentences[-1].endswith('!') and not \
            sentences[-1].endswith('?'):
                response = '. '.join(sentences[:-1]) + '.'

            # Final validation
            if not response or len(response.strip()) < 10:
                response = "I'm here to help! Could you please rephrase your question?"

            return response

        except Exception as e:
            print(f"❌ Generation error: {e}")
            return "I apologize, but I encountered an error generating a response. Please try again."

    def chat(self):
        """Start conversation with the chatbot - FIXED VERSION"""

        if self.model is None:
            print("❌ Cannot start chat - model not loaded!")
            return

        print("\n" + "=" * 60)
        print("🤖 GENERAL CONVERSATION CHATBOT")
        print("=" * 60)
        print(f"Model: {self.model_name}")
        print("Ready to chat about any general topic!")
        print("Type 'quit', 'exit', or 'bye' to end conversation")
        print("Type 'clear' to clean GPU memory")
        print("Type 'long' for longer responses, 'short' for shorter responses")
        print("-" * 60)

        conversation_history = []
        response_length = 400  # Default response length

        while True:
            try:
                user_input = input("\n👤 You: ").strip()

                if user_input.lower() in ['quit', 'exit', 'bye', 'stop']:
                    print("👋 Thanks for the great conversation!")
                    break

                if user_input.lower() == 'clear':
                    cleanup_memory()
                    print("🧹 Memory cleared!")
                    continue

                if user_input.lower() == 'long':
                    response_length = 600
                    print("📝 Switched to longer responses!")
                    continue

                if user_input.lower() == 'short':
                    response_length = 200
                    print("📝 Switched to shorter responses!")
                    continue

                if not user_input:
                    print("🤖 Assistant: Please say something!")
                    continue

                print("🤖 Assistant: ", end="", flush=True)

                # Generate response with current length setting
                response = self.generate_response(user_input, max_new_tokens=response_length)
                print(response)

                # Add to conversation history
                conversation_history.append({"user": user_input, "assistant": response})

                # Limit history to prevent memory issues
                if len(conversation_history) > 10:
                    conversation_history = conversation_history[-5:]

            except KeyboardInterrupt:
                print("\n👋 Conversation ended!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Let me try again...")


# ================================
# PART 7: CONVERSATION-FOCUSED TRAINING (SAME AS BEFORE)
# ================================

def train_general_chatbot():
    """Train chatbot specifically for general conversation"""

    print("🚀 TRAINING GENERAL CONVERSATION CHATBOT")

    # Get best conversational model
    model, tokenizer, model_name = setup_best_conversational_model()

    if model is None:
        print("❌ Could not load any model for training!")
        return None, None

    print(f"✅ Training conversational abilities with: {model_name}")

    # Load conversation-focused data
    dataset = prepare_conversation_dataset(tokenizer, model_name)

    # LoRA config optimized for conversation
    if "llama" in model_name.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "mistral" in model_name.lower():
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "dialogpt" in model_name.lower():
        target_modules = ["c_attn", "c_proj"]
    else:
        target_modules = ["q_proj", "v_proj"]

    peft_config = LoraConfig(
        r=16,  # Good rank for quality
        lora_alpha=32,  # Higher alpha for better learning
        lora_dropout=0.05,  # Low dropout
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )

    # Prepare for training
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📈 Training {trainable_params:,} parameters for conversation")

    # Training optimized for conversation quality
    training_args = TrainingArguments(
        output_dir="./conversational-chatbot",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=50,
        save_strategy="steps",
        save_steps=300,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_steps=500,
        dataloader_drop_last=True,
        report_to=None,
        remove_unused_columns=False,
    )

    # Create trainer (fixed API)
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        tokenizer=tokenizer,
        max_seq_length=512,
        packing=False,
    )

    print("🚀 Training for general conversation abilities...")
    trainer.train()

    print("💾 Saving conversational model...")
    trainer.save_model()
    tokenizer.save_pretrained("./conversational-chatbot")

    print("✅ General conversation chatbot ready!")
    return model, tokenizer


# ================================
# PART 8: QUICK START OPTION
# ================================

def quick_conversation_chatbot():
    """Quick start chatbot without training"""

    print("⚡ QUICK CONVERSATIONAL CHATBOT")
    print("Using pre-trained model optimized for conversation...")

    # Get best model
    model, tokenizer, model_name = setup_best_conversational_model()

    if model is not None:
        chatbot = GeneralChatbot()
        chatbot.model = model
        chatbot.tokenizer = tokenizer
        chatbot.model_name = model_name
        chatbot.chat()
    else:
        print("❌ Could not start quick chatbot!")


# ================================
# PART 9: MAIN EXECUTION
# ================================

def main():
    """Main execution with focus on conversation quality"""

    cleanup_memory()
    check_gpu_memory()

    print("🔧 GPU Status:")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    print("\n" + "=" * 60)
    print("🤖 GENERAL CONVERSATION CHATBOT")
    print("=" * 60)
    print("Focus: Best quality for general topics and conversation")

    print("\nOptions:")
    print("1. 🚀 Train custom conversational chatbot (recommended)")
    print("2. ⚡ Quick start with pre-trained model (immediate)")

    choice = input("\nChoose option (1/2) [default: 1]: ").strip() or "1"

    if choice == "1":
        print("\n🚀 Training custom conversational chatbot...")
        try:
            model, tokenizer = train_general_chatbot()
            if model is not None:
                print("🎉 Starting your trained conversational chatbot...")
                chatbot = GeneralChatbot("./conversational-chatbot")
                chatbot.chat()
            else:
                print("🔄 Training failed, trying quick start...")
                quick_conversation_chatbot()
        except Exception as e:
            print(f"❌ Training error: {e}")
            print("🔄 Switching to quick start...")
            quick_conversation_chatbot()

    elif choice == "2":
        print("\n⚡ Starting quick conversational chatbot...")
        quick_conversation_chatbot()


# ================================
# PYCHARM SETUP FUNCTION
# ================================

def pycharm_setup():
    """Setup for PyCharm/Local environment"""
    print("🔧 Setting up Local PyCharm environment...")

    cleanup_memory()
    check_gpu_memory()
    print("✅ Environment ready!")


def start_general_chatbot():
    """Start the general conversation chatbot"""
    pycharm_setup()
    main()


# ================================
# EXECUTION
# ================================

if __name__ == "__main__":
    start_general_chatbot()