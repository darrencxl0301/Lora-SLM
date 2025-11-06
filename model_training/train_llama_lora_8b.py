#train_llama_lora.py
import os
import platform
import argparse
import random
import time
import math
import warnings
import json
import re
import torch
from collections import Counter
import torch.distributed as dist
from contextlib import nullcontext
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, AutoModelForCausalLM, T5TokenizerFast
from datetime import timedelta
from torch.nn.parallel import DistributedDataParallel
from torch import nn, optim
from model.dataset import LlamaSFTDataset
from transformers import BitsAndBytesConfig
from model.model_scale_lora import apply_lora, save_lora, load_lora

warnings.filterwarnings('ignore')


def setup_ddp():
    """Set up distributed training environment."""
    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        return False  # Not a DDP run
    
    # Set environment variables if not set
    os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12355')
    
    # Get DDP parameters
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    
    # Set device
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    
    # Set backend based on what's available
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    
    # Initialize process group with timeout for stability
    dist.init_process_group(
        backend=backend, 
        timeout=timedelta(minutes=30)
    )
    
    # Optimize NCCL for SYS topology when applicable
    if backend == "nccl":
        # Set NCCL parameters for systems with SYS topology
        os.environ["NCCL_IB_DISABLE"] = "0"  # Enable InfiniBand if available
        os.environ["NCCL_SOCKET_IFNAME"] = "eth0"  # Use ethernet interface
        os.environ["NCCL_DEBUG"] = "WARN"  # Set debug level
        
        # These can help with SYS topology performance
        os.environ["NCCL_P2P_DISABLE"] = "1"  # Can help when GPUs are on different NUMA nodes
        os.environ["NCCL_IB_GID_INDEX"] = "3"  # Try different values (0,1,2,3)
    
    print(f"[DDP] Initialized process {rank}/{world_size} on {device}")
    return True

def cleanup_ddp():
    """Clean up the distributed environment."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if this is the main process in DDP."""
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """Log messages only from the main process."""
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    """Calculate learning rate with cosine decay."""
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))

def log_metrics_to_file(metrics_dict, log_file_path):
    """Log metrics to JSONL file."""
    try:
        with open(log_file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(metrics_dict) + '\n')
    except Exception as e:
        print(f"Error writing to metrics file: {e}")


def calculate_flops_per_step(model, seq_len, vocab_size):
    """Calculate approximate FLOPs per training step."""
    # Get model parameters
    if isinstance(model, DistributedDataParallel):
        params = sum(p.numel() for p in model.module.parameters() if p.requires_grad)
    else:
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Approximate FLOPs for transformer: 6 * params * seq_len
    # This is a simplified estimation for forward + backward pass
    flops_per_step = 6 * params * seq_len
    return flops_per_step


def save_best_lora(model, args, epoch, f1_score, best_f1_score):
    """Save LoRA weights only if it has the best F1 score."""
    if not is_main_process():
        return best_f1_score
        
    if f1_score > best_f1_score:
        # Extract LoRA parameters
        lora_dict = {}
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_to_save = model.module
        else:
            model_to_save = model
            
        for name, param in model_to_save.named_parameters():
            if 'lora' in name and param.requires_grad:
                lora_dict[name] = param.detach().cpu()
        
        # Determine checkpoint path
        checkpoint_path = f'{args.save_dir}/lora/best_{args.lora_name}.pth'
        
        try:
            torch.save(lora_dict, checkpoint_path)
            Logger(f"New best F1 score: {f1_score:.4f} (previous: {best_f1_score:.4f})")
            Logger(f"Saved best LoRA at epoch {epoch+1} to {checkpoint_path}")
            return f1_score
        except Exception as e:
            Logger(f"Error saving best LoRA: {e}")
            return best_f1_score
    
    return best_f1_score

def save_lora_checkpoint(model, path, epoch=None, step=None, args=None):
    """Save LoRA weights safely in distributed environment."""
    if not is_main_process():
        return
        
    # Extract LoRA parameters
    lora_dict = {}
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model_to_save = model.module
    else:
        model_to_save = model
        
    for name, param in model_to_save.named_parameters():
        if 'lora' in name and param.requires_grad:
            lora_dict[name] = param.detach().cpu()
    
    # Determine checkpoint path
    if args:
        checkpoint_path = f'{args.save_dir}/lora/latest_{args.lora_name}.pth'
    else:
        checkpoint_path = path
        
    # Safe saving with temporary file
    temp_path = f"{checkpoint_path}.tmp"
    
    try:
        # Save to temporary file first
        torch.save(lora_dict, temp_path)
        
        # If successful, rename to final filename
        import os
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
        os.rename(temp_path, checkpoint_path)
            
        Logger(f"Saved latest checkpoint at epoch {epoch+1} to {checkpoint_path}")
    except Exception as e:
        Logger(f"Error saving checkpoint: {e}")
        # Don't crash the training process on save error
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass

def calculate_rouge_l(generated_text, expected_text):
    """Calculate ROUGE-L score between generated and expected text."""
    def lcs_length(x, y):
        """Calculate the length of the longest common subsequence."""
        m, n = len(x), len(y)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if x[i-1] == y[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    # Tokenize by words
    generated_words = generated_text.lower().split()
    expected_words = expected_text.lower().split()
    
    if len(generated_words) == 0 and len(expected_words) == 0:
        return 1.0, 1.0, 1.0  # precision, recall, f1
    
    if len(generated_words) == 0 or len(expected_words) == 0:
        return 0.0, 0.0, 0.0
    
    # Calculate LCS length
    lcs_len = lcs_length(generated_words, expected_words)
    
    # Calculate precision and recall
    precision = lcs_len / len(generated_words) if len(generated_words) > 0 else 0.0
    recall = lcs_len / len(expected_words) if len(expected_words) > 0 else 0.0
    
    # Calculate F1 score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1


def calculate_bleu_score(generated_text, expected_text, max_n=4):
    """Calculate BLEU score between generated and expected text."""
    def get_ngrams(text, n):
        """Get n-grams from text."""
        words = text.lower().split()
        if len(words) < n:
            return Counter()
        ngrams = []
        for i in range(len(words) - n + 1):
            ngrams.append(tuple(words[i:i+n]))
        return Counter(ngrams)
    
    def calculate_modified_precision(generated, expected, n):
        """Calculate modified precision for n-grams."""
        gen_ngrams = get_ngrams(generated, n)
        exp_ngrams = get_ngrams(expected, n)
        
        if not gen_ngrams:
            return 0.0
        
        matches = 0
        total = sum(gen_ngrams.values())
        
        for ngram, count in gen_ngrams.items():
            matches += min(count, exp_ngrams.get(ngram, 0))
        
        return matches / total if total > 0 else 0.0
    
    # Tokenize
    generated_words = generated_text.lower().split()
    expected_words = expected_text.lower().split()
    
    if len(generated_words) == 0:
        return 0.0
    
    # Calculate brevity penalty
    gen_len = len(generated_words)
    exp_len = len(expected_words)
    
    if gen_len > exp_len:
        bp = 1.0
    else:
        bp = math.exp(1 - exp_len / gen_len) if gen_len > 0 else 0.0
    
    # Calculate modified precision for n-grams
    precisions = []
    for n in range(1, min(max_n + 1, gen_len + 1)):
        precision = calculate_modified_precision(generated_text, expected_text, n)
        precisions.append(precision)
    
    if not precisions or any(p == 0 for p in precisions):
        return 0.0
    
    # Geometric mean of precisions
    geometric_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    
    return bp * geometric_mean


def calculate_f1_score(generated_text, expected_text):
    """Calculate F1 score between generated and expected text."""
    generated_words = set(generated_text.lower().split())
    expected_words = set(expected_text.lower().split())
    
    if len(generated_words) == 0 and len(expected_words) == 0:
        return 1.0, 1.0, 1.0  # precision, recall, f1
    
    if len(generated_words) == 0 or len(expected_words) == 0:
        return 0.0, 0.0, 0.0
    
    # Calculate intersection
    common_words = generated_words.intersection(expected_words)
    
    # Calculate precision and recall
    precision = len(common_words) / len(generated_words)
    recall = len(common_words) / len(expected_words)
    
    # Calculate F1 score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1


def evaluate_exact_match(model, tokenizer, eval_data_path, device, max_seq_len=1024, max_samples=None, seed=42, debug=False):
    """Evaluate model using exact match on dataset questions."""
    if not os.path.exists(eval_data_path):
        return {"exact_match_rate": 0.0, "total_samples": 0, "error": "eval_data_path not found"}
    
    model.eval()
    exact_matches = 0
    partial_matches = 0  # Simple overlap-based matching
    total_samples = 0
    total_f1_score = 0.0  # For F1 calculation
    total_precision = 0.0
    total_recall = 0.0
    total_rouge_l_precision = 0.0
    total_rouge_l_recall = 0.0
    total_rouge_l_f1 = 0.0
    total_bleu_score = 0.0
    debug_samples = []
    
    try:
        # First pass: read all valid data
        all_data = []
        with open(eval_data_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    
                    # Handle the conversation format: {"conversations": [{"content": "Question?", "role": "user"}, {"content": "Answer", "role": "assistant"}]}
                    if 'conversations' not in data:
                        continue
                    
                    conversations = data['conversations']
                    if len(conversations) < 2:
                        continue
                    
                    # Extract question and expected answer
                    user_msg = None
                    assistant_msg = None
                    
                    for msg in conversations:
                        if msg.get('role') == 'user':
                            user_msg = msg.get('content', '').strip()
                        elif msg.get('role') == 'assistant':
                            assistant_msg = msg.get('content', '').strip()
                            break  # Take the first assistant response
                    
                    if not user_msg or not assistant_msg:
                        continue
                    
                    all_data.append({
                        'question': user_msg,
                        'expected_answer': assistant_msg
                    })
                except:
                    continue
        
        if len(all_data) == 0:
            return {"exact_match_rate": 0.0, "total_samples": 0, "error": "No valid data found"}
        
        # Select samples for evaluation
        if max_samples is None or max_samples >= len(all_data):
            # Use all data
            selected_data = all_data
        else:
            # Randomly sample with fixed seed for reproducibility
            random.seed(seed)
            selected_data = random.sample(all_data, max_samples)
        
        Logger(f"Evaluating on {len(selected_data)} samples (out of {len(all_data)} total)")
        
        # Evaluate selected samples - THIS MUST BE INSIDE THE LOOP
        for i, item in enumerate(selected_data):
            try:  # Add try-except for each sample
                question = item['question']
                expected_answer = item['expected_answer']
                
                # Prepare input for Llama 3.2
                messages = [{"role": "user", "content": question}]
                
                # IMPROVED GENERATION METHOD for Llama 3.2 with fallback
                try:
                    if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
                        inputs = tokenizer.apply_chat_template(
                            messages,
                            add_generation_prompt=True,
                            tokenize=True,
                            return_dict=True,
                            return_tensors="pt",
                        ).to(device)
                    else:
                        # Fallback: manual formatting
                        prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                        inputs = tokenizer(prompt, return_tensors="pt").to(device)
                except Exception as e:
                    # Double fallback: simple format
                    prompt = f"User: {question}\nAssistant: "
                    inputs = tokenizer(prompt, return_tensors="pt").to(device)
                        
                # Check input length
                if inputs['input_ids'].shape[1] > max_seq_len:
                    # Truncate if too long
                    inputs['input_ids'] = inputs['input_ids'][:, -max_seq_len:]
                    if 'attention_mask' in inputs:
                        inputs['attention_mask'] = inputs['attention_mask'][:, -max_seq_len:]
                     
                # Generate with improved parameters
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=256,
                        temperature=0.1,          # Low temperature for consistency
                        top_p=0.9,
                        do_sample=True,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                        repetition_penalty=1.1,
                        early_stopping=True       # Stop at EOS token
                    )
                            
                    # Extract only the generated part (after input)
                    input_length = inputs['input_ids'].shape[1]
                    generated_tokens = outputs[0][input_length:]
                          
                    # Decode generated response
                    generated_text = tokenizer.decode(
                        generated_tokens, 
                        skip_special_tokens=True
                    ).strip()
                            
                    # Handle empty generations
                    if not generated_text:
                        generated_text = "[NO RESPONSE]"
                    
                    # Check exact match
                    is_exact_match = generated_text == expected_answer
                    if is_exact_match:
                        exact_matches += 1
                    
                    # Calculate F1 score
                    precision, recall, f1 = calculate_f1_score(generated_text, expected_answer)
                    total_precision += precision
                    total_recall += recall
                    total_f1_score += f1
                    
                    # Calculate ROUGE-L score
                    rouge_l_precision, rouge_l_recall, rouge_l_f1 = calculate_rouge_l(generated_text, expected_answer)
                    total_rouge_l_precision += rouge_l_precision
                    total_rouge_l_recall += rouge_l_recall
                    total_rouge_l_f1 += rouge_l_f1
                    
                    # Calculate BLEU score
                    bleu_score = calculate_bleu_score(generated_text, expected_answer)
                    total_bleu_score += bleu_score
                    
                    # Check partial match (simple overlap-based)
                    expected_lower = expected_answer.lower()
                    generated_lower = generated_text.lower()
                    
                    expected_words = set(expected_lower.split())
                    generated_words = set(generated_lower.split())
                    
                    # Calculate overlap percentage (different from F1)
                    if len(expected_words) > 0:
                        overlap = len(expected_words.intersection(generated_words)) / len(expected_words)
                        is_partial_match = overlap > 0.3  # 30% word overlap
                    else:
                        is_partial_match = False
                    
                    if is_partial_match:
                        partial_matches += 1
                    
                    # Collect debug info for first few samples
                    if debug and i < 3:
                        # Create input_text for debug with fallback
                        try:
                            if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None:
                                input_text = tokenizer.apply_chat_template(
                                    messages, tokenize=False, add_generation_prompt=True
                                )
                            else:
                                input_text = f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                        except:
                            input_text = f"User: {question}\nAssistant: "
                        
                        debug_samples.append({
                            'question': question,
                            'expected': expected_answer[:200] + "..." if len(expected_answer) > 200 else expected_answer,
                            'generated': generated_text[:200] + "..." if len(generated_text) > 200 else generated_text,
                            'input_text': input_text,
                            'is_exact_match': is_exact_match,
                            'is_partial_match': is_partial_match,
                            'overlap_ratio': overlap,
                            'precision': precision,
                            'recall': recall,
                            'f1': f1,
                            'rouge_l_precision': rouge_l_precision,
                            'rouge_l_recall': rouge_l_recall,
                            'rouge_l_f1': rouge_l_f1,
                            'bleu_score': bleu_score
                        })
                    
                    total_samples += 1
                    
                    # Progress indicator
                    if (i + 1) % 50 == 0:
                        Logger(f"Evaluation progress: {i + 1}/{len(selected_data)} samples")
                        
            except Exception as e:
                if debug:
                    Logger(f"Error processing sample {i}: {e}")
                continue  # Skip problematic samples but continue evaluation
        
        # Calculate final metrics
        exact_match_rate = exact_matches / total_samples if total_samples > 0 else 0.0
        partial_match_rate = partial_matches / total_samples if total_samples > 0 else 0.0
        avg_f1_score = total_f1_score / total_samples if total_samples > 0 else 0.0
        avg_precision = total_precision / total_samples if total_samples > 0 else 0.0
        avg_recall = total_recall / total_samples if total_samples > 0 else 0.0
        avg_rouge_l_precision = total_rouge_l_precision / total_samples if total_samples > 0 else 0.0
        avg_rouge_l_recall = total_rouge_l_recall / total_samples if total_samples > 0 else 0.0
        avg_rouge_l_f1 = total_rouge_l_f1 / total_samples if total_samples > 0 else 0.0
        avg_bleu_score = total_bleu_score / total_samples if total_samples > 0 else 0.0
        
        # Log debug info
        if debug and debug_samples:
            Logger("=== DEBUG: First 3 evaluation samples ===")
            for i, sample in enumerate(debug_samples):
                Logger(f"Sample {i+1}:")
                Logger(f"  Question: {sample['question']}")
                Logger(f"  Expected: '{sample['expected']}'")
                Logger(f"  Generated: '{sample['generated']}'")
                Logger(f"  Exact Match: {sample['is_exact_match']}")
                Logger(f"  Partial Match: {sample['is_partial_match']} (overlap: {sample['overlap_ratio']:.2f})")
                Logger(f"  F1 Score: {sample['f1']:.3f} (P: {sample['precision']:.3f}, R: {sample['recall']:.3f})")
                Logger(f"  ROUGE-L: {sample['rouge_l_f1']:.3f} (P: {sample['rouge_l_precision']:.3f}, R: {sample['rouge_l_recall']:.3f})")
                Logger(f"  BLEU Score: {sample['bleu_score']:.3f}")
                Logger("---")
        
    except Exception as e:
        return {"exact_match_rate": 0.0, "total_samples": 0, "error": str(e)}
    
    model.train()  # Switch back to training mode
    return {
        "exact_match_rate": exact_match_rate,
        "partial_match_rate": partial_match_rate,
        "avg_f1_score": avg_f1_score,
        "avg_precision": avg_precision,
        "avg_recall": avg_recall,
        "avg_rouge_l_precision": avg_rouge_l_precision,
        "avg_rouge_l_recall": avg_rouge_l_recall,
        "avg_rouge_l_f1": avg_rouge_l_f1,
        "avg_bleu_score": avg_bleu_score,
        "exact_matches": exact_matches,
        "partial_matches": partial_matches,
        "total_samples": total_samples,
        "total_available_samples": len(all_data),
        "debug_samples": debug_samples if debug else []
    }
    
def train_epoch(epoch, model, train_loader, optimizer, scaler, args, ctx, iter_per_epoch, best_f1_score, wandb=None, flops_per_step=None, steps_log_file=None, summary_log_file=None, tokenizer=None):
    """Train model for one epoch."""
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    epoch_start_time = time.time()
    
    # Initialize metrics tracking
    total_flops = 0
    step_times = []
    
    # Reset peak memory tracking at start of epoch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    # Set sampler epoch for proper shuffling in DDP
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(epoch)
    
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        step_start_time = time.time()
        
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        with ctx:
            # For DDP compatibility, ensure output structure is properly handled
            res = model(X)
            
            # Check if output is a dict-like object or unwrap it from DDP
            if hasattr(res, 'logits'):
                logits = res.logits
                aux_loss = res.aux_loss if hasattr(res, 'aux_loss') else 0
            elif isinstance(res, dict):
                logits = res['logits']
                aux_loss = res.get('aux_loss', 0)
            else:
                logits = res  # Assume res is directly the logits tensor
                aux_loss = 0
                
            loss = loss_fct(
                logits.view(-1, logits.size(-1)),
                Y.view(-1)
            ).view(Y.size())
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            if aux_loss != 0:
                loss += aux_loss
            loss = loss / args.accumulation_steps

        # Scale loss and perform backward pass
        scaler.scale(loss).backward()

        # Calculate gradient norm and other metrics
        grad_norm = 0.0
        if (step + 1) % args.accumulation_steps == 0:
            # Unscale gradients for clipping and norm calculation
            scaler.unscale_(optimizer)
            
            # Calculate gradient L2 norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # Update parameters
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients
            optimizer.zero_grad(set_to_none=True)

        # Calculate step metrics
        step_end_time = time.time()
        step_time = step_end_time - step_start_time
        step_times.append(step_time)
        
        # Calculate throughput (samples per second)
        throughput = args.batch_size / step_time
        
        # Update cumulative FLOPs
        if flops_per_step:
            total_flops += flops_per_step
        
        # Log progress with enhanced metrics
        if step % args.log_interval == 0:
            spend_time = time.time() - epoch_start_time
            eta_minutes = spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
            
            # Get current GPU memory usage
            peak_memory_mb = 0
            if torch.cuda.is_available():
                peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            
            # Calculate average step time
            avg_step_time = sum(step_times[-100:]) / min(len(step_times), 100)  # Last 100 steps
            
            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iter_per_epoch}) '
                f'loss:{loss.item() * args.accumulation_steps:.3f} '
                f'lr:{optimizer.param_groups[-1]["lr"]:.8f} '
                f'grad_norm:{grad_norm:.3f} '
                f'step_time:{step_time:.3f}s '
                f'throughput:{throughput:.1f}samples/s '
                f'peak_mem:{peak_memory_mb:.0f}MB '
                f'ETA:{eta_minutes:.1f}min')

            # Prepare metrics for logging
            metrics_dict = {
                "timestamp": time.time(),
                "lora_name": args.lora_name,
                "lora_rank": args.lora_rank,
                "lora_scale": args.lora_scale,
                "epoch": epoch + 1,
                "step": step,
                "global_step": epoch * iter_per_epoch + step,
                "loss": loss.item() * args.accumulation_steps,
                "lr": optimizer.param_groups[-1]['lr'],
                "grad_norm": float(grad_norm),
                "step_time": step_time,
                "avg_step_time": avg_step_time,
                "throughput": throughput,
                "peak_memory_mb": peak_memory_mb,
                "eta_minutes": eta_minutes,
                "batch_size": args.batch_size,
                "accumulation_steps": args.accumulation_steps
            }
            
            # Add cumulative FLOPs if available
            if flops_per_step:
                metrics_dict["cumulative_tflops"] = total_flops / 1e12
                metrics_dict["step_gflops"] = flops_per_step / 1e9
            
            # Log to JSONL file
            if steps_log_file and is_main_process():
                log_metrics_to_file(metrics_dict, steps_log_file)

            if wandb is not None and is_main_process():
                wandb.log(metrics_dict)
    
    # Log epoch summary
    epoch_time = time.time() - epoch_start_time
    avg_step_time = sum(step_times) / len(step_times)
    total_samples = len(train_loader) * args.batch_size
    epoch_throughput = total_samples / epoch_time
    
    Logger(f"Epoch {epoch + 1} Summary:")
    Logger(f"  - Total time: {epoch_time:.2f}s")
    Logger(f"  - Avg step time: {avg_step_time:.3f}s")
    Logger(f"  - Epoch throughput: {epoch_throughput:.1f} samples/s")
    if flops_per_step:
        epoch_flops = len(train_loader) * flops_per_step
        Logger(f"  - Epoch FLOPs: {epoch_flops/1e12:.3f} TFLOPs")
    
    # Log epoch summary to JSONL file
    if summary_log_file and is_main_process():
        epoch_summary = {
            "timestamp": time.time(),
            "lora_name": args.lora_name,
            "lora_rank": args.lora_rank,
            "lora_scale": args.lora_scale,
            "epoch": epoch + 1,
            "epoch_summary": True,
            "epoch_time": epoch_time,
            "avg_step_time": avg_step_time,
            "epoch_throughput": epoch_throughput,
            "total_samples": total_samples,
            "steps_per_epoch": len(train_loader)
        }
        if flops_per_step:
            epoch_summary["epoch_tflops"] = epoch_flops / 1e12
        
        log_metrics_to_file(epoch_summary, summary_log_file)
    
    # Perform evaluation at end of epoch
    if is_main_process() and tokenizer is not None:
        Logger("Starting exact match evaluation...")
        eval_start_time = time.time()
        
        eval_results = evaluate_exact_match(
            model=model,
            tokenizer=tokenizer,
            eval_data_path=args.data_path,  # Use same dataset for evaluation
            device=args.device,
            max_seq_len=args.max_seq_len,
            max_samples=args.eval_samples if args.eval_samples > 0 else None,  # None means use all samples
            seed=args.eval_seed,  # Use eval_seed for reproducible sampling
            debug=(epoch == 0)  # Enable debug for first epoch
        )
        
        eval_time = time.time() - eval_start_time
        

        Logger(f"Evaluation Results:")
        Logger(f"  - Exact Match Rate: {eval_results['exact_match_rate']:.3f}")
        Logger(f"  - F1 Score: {eval_results.get('avg_f1_score', 0.0):.3f}")
        Logger(f"  - Precision: {eval_results.get('avg_precision', 0.0):.3f}")
        Logger(f"  - Recall: {eval_results.get('avg_recall', 0.0):.3f}")
        Logger(f"  - ROUGE-L F1: {eval_results.get('avg_rouge_l_f1', 0.0):.3f}")
        Logger(f"  - ROUGE-L Precision: {eval_results.get('avg_rouge_l_precision', 0.0):.3f}")
        Logger(f"  - ROUGE-L Recall: {eval_results.get('avg_rouge_l_recall', 0.0):.3f}")
        Logger(f"  - BLEU Score: {eval_results.get('avg_bleu_score', 0.0):.3f}")
        Logger(f"  - Partial Match Rate: {eval_results.get('partial_match_rate', 0.0):.3f}")
        Logger(f"  - Exact Matches: {eval_results.get('exact_matches', 0)}/{eval_results['total_samples']}")
        Logger(f"  - Partial Matches: {eval_results.get('partial_matches', 0)}/{eval_results['total_samples']}")
        if 'total_available_samples' in eval_results:
            Logger(f"  - Total Available Samples: {eval_results['total_available_samples']}")
        Logger(f"  - Evaluation Time: {eval_time:.2f}s")
        
        # Log evaluation results to JSONL file
        if summary_log_file:
            eval_log = {
                "timestamp": time.time(),
                "lora_name": args.lora_name,
                "lora_rank": args.lora_rank,
                "lora_scale": args.lora_scale,
                "epoch": epoch + 1,
                "evaluation": True,
                "exact_match_rate": eval_results['exact_match_rate'],
                "f1_score": eval_results.get('avg_f1_score', 0.0),
                "precision": eval_results.get('avg_precision', 0.0),
                "recall": eval_results.get('avg_recall', 0.0),
                "rouge_l_f1": eval_results.get('avg_rouge_l_f1', 0.0),
                "rouge_l_precision": eval_results.get('avg_rouge_l_precision', 0.0),
                "rouge_l_recall": eval_results.get('avg_rouge_l_recall', 0.0),
                "bleu_score": eval_results.get('avg_bleu_score', 0.0),
                "partial_match_rate": eval_results.get('partial_match_rate', 0.0),
                "exact_matches": eval_results.get('exact_matches', 0),
                "partial_matches": eval_results.get('partial_matches', 0),
                "total_eval_samples": eval_results['total_samples'],
                "total_available_samples": eval_results.get('total_available_samples', 0),
                "eval_seed": args.eval_seed,
                "eval_time": eval_time
            }
            
            if 'error' in eval_results:
                eval_log['eval_error'] = eval_results['error']
            
            log_metrics_to_file(eval_log, summary_log_file)
        
        # Log to wandb if available
        if wandb is not None:
            wandb.log({
                "exact_match_rate": eval_results['exact_match_rate'],
                "f1_score": eval_results.get('avg_f1_score', 0.0),
                "rouge_l_f1": eval_results.get('avg_rouge_l_f1', 0.0),
                "bleu_score": eval_results.get('avg_bleu_score', 0.0),
                "exact_matches": eval_results.get('exact_matches', 0),
                "total_eval_samples": eval_results['total_samples'],
                "eval_time": eval_time,
                "epoch": epoch + 1
            })
    
    # Save best LoRA based on F1 score and latest checkpoint
    if is_main_process() and 'eval_results' in locals():
        current_f1 = eval_results.get('avg_f1_score', 0.0)
        best_f1_score = save_best_lora(model, args, epoch, current_f1, best_f1_score)
    
    # Always save latest checkpoint for resuming
    save_lora_checkpoint(model, None, epoch, step, args)
    
    # Synchronize processes before returning
    if dist.is_initialized():
        dist.barrier()
    
    return best_f1_score


def init_model(args):
    """Initialize and prepare model for training."""
    # Load Llama 3 8B Instruct model
    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Add 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Apply LoRA to model with scaling parameter
    apply_lora(model, rank=args.lora_rank, scaling=args.lora_scale) 
    
    # Freeze parameters except LoRA
    for name, param in model.named_parameters():
        if 'lora' not in name:
            param.requires_grad = False
    
    # Log parameter counts
    total_params = sum(p.numel() for p in model.parameters()) 
    lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
    if is_main_process():
        Logger(f"Starting LoRA training with configuration:")
        Logger(f"- Model: Meta-Llama-3-8B-Instruct")
        Logger(f"- Max sequence length: {args.max_seq_len}")
        Logger(f"- Batch size: {args.batch_size}")
        Logger(f"- Learning rate: {args.learning_rate}")
        Logger(f"- LoRA rank: {args.lora_rank}")
        Logger(f"- LoRA scale: {args.lora_scale}")
    
    # Wrap model with DDP if needed
    if dist.is_initialized():
        # For better performance, exclude position embeddings from DDP
        model._ddp_params_and_buffers_to_ignore = {"pos_cis"}
        
        # Set DDP bucket size for better communication optimization
        bucket_size_mb = 25
        
        # Wrap model with DDP
        model = DistributedDataParallel(
            model, 
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False,
            bucket_cap_mb=bucket_size_mb
        )
    
    return model, tokenizer


def load_checkpoint(model, optimizer, args):
    """Load checkpoint if available for resuming training."""
    latest_ckp_path = f'{args.save_dir}/lora/latest_{args.lora_name}.pth'
    best_ckp_path = f'{args.save_dir}/lora/best_{args.lora_name}.pth'
    
    start_epoch = 0  # Default start epoch
    
    if os.path.exists(latest_ckp_path) and args.resume:
        Logger(f"Loading latest checkpoint from {latest_ckp_path}")
        state_dict = torch.load(latest_ckp_path, map_location=args.device)
        
        # Handle model loading for DDP vs non-DDP
        if isinstance(model, DistributedDataParallel):
            for name, param in model.module.named_parameters():
                if name in state_dict and 'lora' in name:
                    param.data.copy_(state_dict[name])
        else:
            for name, param in model.named_parameters():
                if name in state_dict and 'lora' in name:
                    param.data.copy_(state_dict[name])
        
        Logger(f"Resumed training from {latest_ckp_path}")
        return start_epoch + 1  # Start from next epoch
    
    return start_epoch


def main():
    parser = argparse.ArgumentParser(description="Llama 3.2 LoRA Training")
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=5e-4)#5e-4 6e-4 7e-4 1e-3 8.5e-4
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="Llama-3.2-LoRA-SFT")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_iters", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=1)
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument('--max_seq_len', default=1024, type=int)
    parser.add_argument("--data_path", type=str, default="./dataset/lora_data2_deduplicated.jsonl")
    parser.add_argument("--lora_rank", type=int, default=2730, help="LoRA rank")
    parser.add_argument("--lora_scale", type=float, default=5460.0, help="LoRA scale parameter")
    parser.add_argument("--lora_name", type=str, default="llama3_8b_lora_2730_80", help="lora_HRM...)")
    parser.add_argument("--eval_samples", type=int, default=0, help="Number of samples for evaluation (0 = use all samples)")
    parser.add_argument("--eval_seed", type=int, default=42, help="Random seed for evaluation sample selection")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    args = parser.parse_args()

    # Initialize distributed environment
    is_ddp = setup_ddp()
    
    # Set local rank for DDP
    if is_ddp:
        args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        args.device = f"cuda:{args.local_rank}"
    
    # Create output directories
    args.save_dir = os.path.join(args.out_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(f"{args.save_dir}/lora", exist_ok=True)
    os.makedirs(f"{args.save_dir}/metrics", exist_ok=True)  # Create metrics directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Set up metrics logging file
    
    # Log training start metadata
    steps_log_file = f"{args.save_dir}/metrics/{args.lora_name}_steps.jsonl"
    summary_log_file = f"{args.save_dir}/metrics/{args.lora_name}_summary.jsonl"
    
    # Log training start metadata to summary file only
    if is_main_process():
        training_metadata = {
            "timestamp": time.time(),
            "lora_name": args.lora_name,
            "lora_rank": args.lora_rank,
            "lora_scale": args.lora_scale,
            "training_start": True,
            "config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "max_seq_len": args.max_seq_len,
                "data_path": args.data_path,
                "accumulation_steps": args.accumulation_steps,
                "grad_clip": args.grad_clip,
                "dtype": args.dtype
            }
        }
        log_metrics_to_file(training_metadata, summary_log_file)
    
    # Set deterministic seed
    seed = 1337 + (dist.get_rank() if dist.is_initialized() else 0)
    torch.manual_seed(seed)
    
    # Set up mixed precision context
    device_type = "cuda" if "cuda" in args.device else "cpu"
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=getattr(torch, args.dtype))

    # Initialize wandb for the main process only
    wandb = None
    if args.use_wandb and is_main_process():
        import wandb
        run_name = f"Llama-3.2-LoRA-SFT-{args.lora_name}-BS{args.batch_size}"
        if dist.is_initialized():
            run_name += f"-DDP{dist.get_world_size()}"
        
        wandb.init(project=args.wandb_project, name=run_name)
        wandb.config.update(args)

    # Initialize model and tokenizer
    model, tokenizer = init_model(args)
    
    # Calculate FLOPs per step for efficiency metrics
    vocab_size = len(tokenizer) if hasattr(tokenizer, '__len__') else 32000  # Fallback value
    flops_per_step = calculate_flops_per_step(model, args.max_seq_len, vocab_size)
    
    # # Get all LoRA parameters
    # lora_params = [p for n, p in model.named_parameters() if 'lora' in n and p.requires_grad]


    print("=== Parameter Debug Info ===")
    total_params = 0
    lora_params_found = 0
    
    for name, param in model.named_parameters():
        total_params += 1
        if 'lora' in name.lower():
            lora_params_found += 1
            print(f"LoRA param found: {name}, shape: {param.shape}, requires_grad: {param.requires_grad}")
    
    print(f"Total parameters: {total_params}")
    print(f"LoRA parameters found: {lora_params_found}")
    print("=== End Debug Info ===")
    
    # Get all LoRA parameters
    lora_params = [p for n, p in model.named_parameters() if 'lora' in n and p.requires_grad]
    print(f"LoRA params for optimizer: {len(lora_params)}")
    
    if len(lora_params) == 0:
        print("ERROR: No LoRA parameters found!")
        print("Available parameter names:")
        for name, _ in model.named_parameters():
            if 'lora' in name.lower() or 'adapter' in name.lower():
                print(f"  - {name}")
                
    # Initialize optimizer
    optimizer = optim.AdamW(lora_params, lr=args.learning_rate)
    
    # Initialize dataset and dataloader
    train_ds = LlamaSFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    
    # DDP requires drop_last=True for stability
    drop_last = is_ddp
    
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        drop_last=drop_last,
        shuffle=not is_ddp,  # Don't shuffle if using DDP - sampler does it
        num_workers=args.num_workers,
        sampler=train_sampler
    )

    # Initialize gradient scaler for mixed precision
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    
    # Calculate iterations per epoch
    iter_per_epoch = len(train_loader)
    
    # Log training configuration with enhanced metrics info
    if is_main_process():
        Logger(f"Starting LoRA training with configuration:")
        Logger(f"- Model: Llama-3.2-1B")
        Logger(f"- Max sequence length: {args.max_seq_len}")
        Logger(f"- Batch size: {args.batch_size}")
        Logger(f"- Learning rate: {args.learning_rate}")
        Logger(f"- LoRA rank: {args.lora_rank}")
        Logger(f"- LoRA scale: {args.lora_scale}")
        Logger(f"- Estimated FLOPs per step: {flops_per_step/1e9:.2f} GFLOPs")
        Logger(f"- Number of GPUs: {dist.get_world_size() if is_ddp else 1}")
        Logger(f"- Mixed precision: {args.dtype}")
        Logger(f"- Gradient accumulation steps: {args.accumulation_steps}")
        Logger(f"- Effective batch size: {args.batch_size * args.accumulation_steps * (dist.get_world_size() if is_ddp else 1)}")
        Logger(f"- LoRA name: {args.lora_name}")
        Logger(f"- Steps log file: {steps_log_file}")
        Logger(f"- Summary log file: {summary_log_file}")
        Logger(f"- Evaluation samples: {'All' if args.eval_samples == 0 else args.eval_samples}")
        Logger(f"- Evaluation seed: {args.eval_seed}")
    
    # Training loop
    start_epoch = load_checkpoint(model, optimizer, args)
    best_f1_score = 0.0  # Track best F1 score
    
    # Training loop
    total_start_time = time.time()
    try:
        for epoch in range(start_epoch, args.epochs):
            best_f1_score = train_epoch(
                epoch=epoch,
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                args=args,
                ctx=ctx,
                iter_per_epoch=iter_per_epoch,
                best_f1_score=best_f1_score,  # Add this parameter
                wandb=wandb,
                flops_per_step=flops_per_step,
                steps_log_file=steps_log_file,
                summary_log_file=summary_log_file,
                tokenizer=tokenizer
            )
    except Exception as e:
        Logger(f"Error during training: {e}")
        raise
    finally:
        # Clean up process group
        cleanup_ddp()
        
        # Log total training time and final metrics
        if is_main_process():
            total_training_time = time.time() - total_start_time
            total_training_flops = args.epochs * iter_per_epoch * flops_per_step
            
            Logger(f"Training Complete!")
            Logger(f"Best F1 Score Achieved: {best_f1_score:.4f}")
            Logger(f"Best model saved at: {args.save_dir}/lora/best_{args.lora_name}.pth")
            Logger(f"Latest model saved at: {args.save_dir}/lora/latest_{args.lora_name}.pth")
            Logger(f"Total Training Time: {total_training_time // 3600:.0f}h {total_training_time % 3600 // 60:.0f}m {total_training_time % 60:.0f}s")
            Logger(f"Total FLOPs: {total_training_flops/1e12:.3f} TFLOPs")
            Logger(f"Average FLOPs/second: {total_training_flops/total_training_time/1e12:.3f} TFLOPs/s")
            
            # Log final summary to JSONL file
            final_summary = {
                "timestamp": time.time(),
                "lora_name": args.lora_name,
                "lora_rank": args.lora_rank,
                "lora_scale": args.lora_scale,
                "training_complete": True,
                "best_f1_score": best_f1_score,
                "total_training_time": total_training_time,
                "total_training_tflops": total_training_flops/1e12,
                "avg_tflops_per_second": total_training_flops/total_training_time/1e12,
                "total_epochs": args.epochs,
                "total_steps": args.epochs * iter_per_epoch
            }
            log_metrics_to_file(final_summary, summary_log_file)
            
            # Close wandb
            if wandb is not None:
                wandb.log({
                    "best_f1_score": best_f1_score,
                    "total_training_time": total_training_time,
                    "total_training_tflops": total_training_flops/1e12,
                    "avg_tflops_per_second": total_training_flops/total_training_time/1e12
                })
                wandb.finish()


if __name__ == "__main__":
    main()