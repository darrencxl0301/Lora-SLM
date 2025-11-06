# eval_llama_lora.py
import argparse
import random
import time
import numpy as np
import torch
import warnings
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.model_scale_lora import apply_lora, load_lora

warnings.filterwarnings('ignore')


def init_model(args):
    """Initialize Llama model with LoRA for evaluation."""
    # Load tokenizer and model from Llama 3.2 1B Instruct
    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(model_name).to(args.device)
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Apply LoRA architecture
    apply_lora(model, rank=args.lora_rank, scaling=args.lora_scale)
    
    # Load LoRA weights if specified
    if args.lora_path and os.path.exists(args.lora_path):
        print(f"Loading LoRA weights from {args.lora_path}")
        load_lora(model, args.lora_path)
    else:
        print("No LoRA weights loaded - using base model with LoRA architecture")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    lora_params = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
    
    print(f'Total Parameters: {total_params / 1e6:.2f}M')
    print(f'LoRA Parameters: {lora_params / 1e6:.2f}M ({lora_params / total_params * 100:.2f}%)')
    
    return model.eval().to(args.device), tokenizer


def get_prompt_data(args):
    """Get evaluation prompts based on the task type."""
    if args.eval_type == 'chat':
        # General chat prompts
        prompt_data = [
            "What is artificial intelligence?",
            "Explain the concept of machine learning.",
            "How do neural networks work?",
            "What are the benefits of renewable energy?",
            "Describe the process of photosynthesis.",
            "What is the importance of data privacy?",
            "How can we address climate change?",
            "Explain quantum computing in simple terms.",
            "What makes a good leader?",
            "How does the internet work?"
        ]
    elif args.eval_type == 'hr':
        # HR-specific prompts
        prompt_data = [
            "How can HR ensure diversity and inclusion in the workplace?",
            "What are the key components of an effective employee handbook?",
            "How should HR handle workplace harassment complaints?",
            "What are the common labor laws HR professionals should be aware of?",
            "How can HR ensure fair and unbiased hiring practices?",
            "What strategies can HR use to improve employee retention?",
            "How should performance reviews be conducted effectively?",
            "What are the best practices for onboarding new employees?",
            "How can HR support employee mental health and wellbeing?",
            "What role does HR play in organizational change management?"
        ]
    elif args.eval_type == 'custom' and args.custom_prompts:
        # Custom prompts from file
        try:
            with open(args.custom_prompts, 'r', encoding='utf-8') as f:
                prompt_data = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Error loading custom prompts: {e}")
            prompt_data = ["What is your name?"]  # Fallback
    else:
        # Default single prompt
        prompt_data = ["What is your name?"]
    
    return prompt_data


def evaluate_on_dataset(model, tokenizer, dataset_path, device, max_seq_len=1024, max_samples=None, temperature=0.7, top_p=0.9):
    """Evaluate model on a dataset file (JSONL format)."""
    if not os.path.exists(dataset_path):
        print(f"Dataset file not found: {dataset_path}")
        return None
    
    print(f"Evaluating on dataset: {dataset_path}")
    
    # Load dataset
    data_samples = []
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if 'conversations' in data:
                        conversations = data['conversations']
                        user_msg = None
                        assistant_msg = None
                        
                        for msg in conversations:
                            if msg.get('role') == 'user':
                                user_msg = msg.get('content', '').strip()
                            elif msg.get('role') == 'assistant':
                                assistant_msg = msg.get('content', '').strip()
                                break
                        
                        if user_msg and assistant_msg:
                            data_samples.append({
                                'question': user_msg,
                                'expected': assistant_msg
                            })
                except:
                    continue
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None
    
    if not data_samples:
        print("No valid samples found in dataset")
        return None
    
    # Sample subset if requested
    if max_samples and max_samples < len(data_samples):
        random.seed(42)  # For reproducibility
        data_samples = random.sample(data_samples, max_samples)
    
    print(f"Evaluating on {len(data_samples)} samples")
    
    results = []
    start_time = time.time()
    
    for i, sample in enumerate(data_samples):
        question = sample['question']
        expected = sample['expected']
        
        # Generate response
        messages = [{"role": "user", "content": question}]
        
        try:
            # Prepare input with fallback for chat template
            try:
                if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:

                    input_text = f"""    
                    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
                    You are a Malaysian HR expert. Answer questions about Malaysian employment law accurately.
                    
                    Instructions for your response:
                    1.  **Clarity:** Use clear, correct English grammar and structure.
                    2.  **Completeness:** Provide full answers to the question.
                    3.  **Legal Terms:** Use proper Malaysian legal words.
                    4.  **Structure:** Organize your answer with clear sections or bullet points.
                    5.  **Accuracy:** Ensure all legal information is correct.
                    
                    <|eot_id|><|start_header_id|>user<|end_header_id|>
                    Question: {question}
                    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
                    """
                else:
                    # Fallback: manual formatting
                    input_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True
                    )
            except Exception as e:
                # Double fallback: simple format
                input_text = f"User: {question}\nAssistant: "
            
            # Tokenize
            inputs = tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_len
            ).to(device)
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Extract generated text
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            results.append({
                'question': question,
                'expected': expected,
                'generated': generated_text,
                'input_text': input_text
            })
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                elapsed = time.time() - start_time
                print(f"Progress: {i + 1}/{len(data_samples)} ({elapsed:.1f}s)")
        
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    return results


def setup_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def interactive_chat(model, tokenizer, args):
    """Interactive chat mode."""
    print("=== Interactive Chat Mode ===")
    print("Type 'quit' to exit")
    print("-" * 40)
    
    messages = []
    
    while True:
        user_input = input("👤 You: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue
        
        # Add user message
        messages.append({"role": "user", "content": user_input})
        
        # Keep conversation history manageable
        if len(messages) > args.max_history * 2:  # Each turn = user + assistant
            messages = messages[-args.max_history * 2:]
        
        try:
            # Prepare input with fallback
            try:
                if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
                    input_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True
                    )
                else:
                    # Fallback: manual formatting for last message
                    input_text = f"<|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            except Exception as e:
                # Double fallback
                input_text = f"User: {user_input}\nAssistant: "
            
            inputs = tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_seq_len
            ).to(args.device)
            
            # Generate response
            print("🤖 Assistant: ", end="", flush=True)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
                
                input_length = inputs['input_ids'].shape[1]
                generated_tokens = outputs[0][input_length:]
                response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
                print(response)
            
            # Add assistant response to conversation
            messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            print(f"Error generating response: {e}")
        
        print("-" * 40)


def batch_evaluation(model, tokenizer, prompts, args):
    """Batch evaluation mode."""
    print("=== Batch Evaluation Mode ===")
    print(f"Evaluating {len(prompts)} prompts")
    print("-" * 40)
    
    # setup_seed(args.seed)
    
    for i, prompt in enumerate(prompts):
        print(f"[{i+1}/{len(prompts)}] 👤 User: {prompt}")
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            # Prepare input with fallback
            try:
                if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
                    input_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True
                    )
                else:
                    # Fallback: manual formatting
                    input_text = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            except Exception as e:
                # Double fallback
                input_text = f"User: {prompt}\nAssistant: "
            
            inputs = tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_seq_len
            ).to(args.device)
            
            # Generate response
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Extract generated text
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            print(f"🤖 Assistant: {response}")
            
        except Exception as e:
            print(f"🤖 Assistant: [Error: {e}]")
        
        print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Llama Model with LoRA")
    
    # Model and LoRA configuration
    parser.add_argument('--lora_path', type=str, default=None, 
                        help='Path to LoRA weights file (e.g., out/lora/best_llama32_lora_experiment_1.pth)')
    parser.add_argument('--lora_rank', type=int, default=1365, 
                        help='LoRA rank (must match training)')
    parser.add_argument('--lora_scale', type=float, default=2.0, 
                        help='LoRA scaling parameter (must match training)')
    
    # Generation parameters
    parser.add_argument('--temperature', type=float, default=0,
                        help='Sampling temperature')
    parser.add_argument('--top_p', type=float, default=0.85,
                        help='Top-p sampling parameter')
    parser.add_argument('--max_new_tokens', type=int, default=512,
                        help='Maximum new tokens to generate')
    parser.add_argument('--max_seq_len', type=int, default=1024,
                        help='Maximum input sequence length')
    
    # Evaluation mode
    parser.add_argument('--mode', type=str, choices=['interactive', 'batch', 'dataset'], 
                        default='interactive',
                        help='Evaluation mode: interactive chat, batch prompts, or dataset evaluation')
    parser.add_argument('--eval_type', type=str, choices=['chat', 'hr', 'custom'], 
                        default='chat',
                        help='Type of evaluation prompts for batch mode')
    parser.add_argument('--custom_prompts', type=str, default=None,
                        help='Path to custom prompts file (one prompt per line)')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Path to dataset file for dataset evaluation mode')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to evaluate (None = all)')
    
    # Other parameters
    parser.add_argument('--device', type=str, 
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for inference')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--stream', action='store_true',
                        help='Enable streaming output (interactive mode only)')
    parser.add_argument('--max_history', type=int, default=5,
                        help='Maximum conversation history to keep (interactive mode)')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Save evaluation results to file (dataset mode only)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode == 'dataset' and not args.dataset_path:
        parser.error("--dataset_path is required for dataset evaluation mode")
    
    if args.eval_type == 'custom' and not args.custom_prompts:
        parser.error("--custom_prompts is required when eval_type is 'custom'")
    
    print("Initializing model...")
    model, tokenizer = init_model(args)
    
    if args.mode == 'interactive':
        interactive_chat(model, tokenizer, args)
    
    elif args.mode == 'batch':
        prompts = get_prompt_data(args)
        batch_evaluation(model, tokenizer, prompts, args)
    
    elif args.mode == 'dataset':
        results = evaluate_on_dataset(
            model=model,
            tokenizer=tokenizer,
            dataset_path=args.dataset_path,
            device=args.device,
            max_seq_len=args.max_seq_len,
            max_samples=args.max_samples,
            temperature=args.temperature,
            top_p=args.top_p
        )
        
        if results:
            print(f"\nEvaluation completed! Processed {len(results)} samples.")
            
            # Save results if requested
            if args.output_file:
                try:
                    with open(args.output_file, 'w', encoding='utf-8') as f:
                        for result in results:
                            f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    print(f"Results saved to: {args.output_file}")
                except Exception as e:
                    print(f"Error saving results: {e}")
            
            # Show a few examples
            print("\n=== Sample Results ===")
            for i, result in enumerate(results[:3]):
                print(f"\nSample {i+1}:")
                print(f"Question: {result['question']}")
                print(f"Expected: {result['expected'][:100]}...")
                print(f"Generated: {result['generated'][:100]}...")
        else:
            print("Evaluation failed!")


if __name__ == "__main__":
    main()