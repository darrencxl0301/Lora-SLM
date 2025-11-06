import os
import platform
import argparse
import time
import math
import warnings
import pandas as pd
import torch
import torch.distributed as dist
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler
from contextlib import nullcontext
from datetime import timedelta
import numpy as np
import json
from pathlib import Path

from transformers import AutoTokenizer

from model.model import TransformerLM
from model.LMConfig import LMConfig
from model.dataset import PretrainDataset

warnings.filterwarnings('ignore')


def get_system_metrics(local_rank):
    """Get system resource metrics including GPU and CPU memory."""
    metrics = {
        'gpu_memory_used_mb': 0,
        'gpu_memory_total_mb': 0,
        'cpu_memory_mb': 0,
        'gpu_utilization': 0
    }
    
    try:
        import psutil
        import pynvml
        
        # CPU memory
        cpu_memory = psutil.virtual_memory()
        metrics['cpu_memory_mb'] = cpu_memory.used / (1024 * 1024)
        
        # GPU metrics
        pynvml.nvmlInit()
        device_id = local_rank if local_rank >= 0 else 0
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        
        # GPU memory
        gpu_memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        metrics['gpu_memory_used_mb'] = gpu_memory.used / (1024 * 1024)
        metrics['gpu_memory_total_mb'] = gpu_memory.total / (1024 * 1024)


        def get_gpu_utilization(handle):
            """Get more accurate GPU utilization by sampling."""
            import time
            
            # Take multiple samples
            samples = []
            for _ in range(3):
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                samples.append(util.gpu)
                time.sleep(0.05)  # Short delay between samples
            
            # Return the max utilization seen
            return max(samples)
            
        metrics['gpu_utilization'] = get_gpu_utilization(handle)
        
    except (ImportError, Exception) as e:
        # Fallback for GPU memory using torch
        try:
            if torch.cuda.is_available():
                # This may be underreporting - only captures PyTorch allocated memory
                metrics['gpu_memory_used_mb'] = torch.cuda.memory_allocated() / (1024 * 1024)
                metrics['gpu_memory_total_mb'] = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
                
                # Better reporting - get all memory including cached
                metrics['gpu_memory_used_mb'] = torch.cuda.memory_reserved() / (1024 * 1024)
        except:
            pass
            
        # Fallback for CPU memory
        try:
            import psutil
            cpu_memory = psutil.virtual_memory()
            metrics['cpu_memory_mb'] = cpu_memory.used / (1024 * 1024)
        except:
            pass
    
    return metrics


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


def save_evaluation_metrics(metrics_history, args, lm_config, dataset_name, step_metrics=None):
    """Save comprehensive evaluation metrics to JSON and CSV files."""
    if not is_main_process():
        return
    
    # Create metrics directory
    metrics_dir = os.path.join(args.save_dir, 'metrics')
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Generate filename with dataset name
    moe_suffix = '_moe' if lm_config.use_moe else ''
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Simple naming: datasetname_metrics
    base_filename = f"{dataset_name}_metrics"
    
    # Save as JSON (detailed metrics)
    json_filename = f"{base_filename}_{timestamp}.json"
    json_path = os.path.join(metrics_dir, json_filename)
    
    # Save as CSV (for easy analysis)
    csv_filename = f"{base_filename}_{timestamp}.csv"
    csv_path = os.path.join(metrics_dir, csv_filename)
    
    # Prepare comprehensive metrics data
    training_summary = {
        "model_config": {
            "dim": lm_config.dim,
            "n_layers": lm_config.n_layers,
            "max_seq_len": lm_config.max_seq_len,
            "use_moe": lm_config.use_moe,
            "vocab_size": getattr(lm_config, 'vocab_size', 'unknown')
        },
        "training_config": {
            "dataset_name": dataset_name,
            "data_path": args.data_path,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "accumulation_steps": args.accumulation_steps,
            "grad_clip": args.grad_clip,
            "dtype": args.dtype
        },
        "training_metrics": metrics_history,
        "final_performance": {
            "final_loss": metrics_history[-1]['mean_loss'] if metrics_history else None,
            "final_perplexity": metrics_history[-1]['mean_perplexity'] if metrics_history else None,
            "best_loss": min([m['mean_loss'] for m in metrics_history]) if metrics_history else None,
            "best_perplexity": min([m['mean_perplexity'] for m in metrics_history]) if metrics_history else None,
            "avg_tokens_per_second": np.mean([m['mean_tokens_per_second'] for m in metrics_history]) if metrics_history else None,
            "avg_gpu_utilization": np.mean([m['mean_gpu_utilization'] for m in metrics_history]) if metrics_history else None,
            "avg_gpu_memory_used_mb": np.mean([m['mean_gpu_memory_used_mb'] for m in metrics_history]) if metrics_history else None,
            "avg_cpu_memory_mb": np.mean([m['mean_cpu_memory_mb'] for m in metrics_history]) if metrics_history else None
        },
        "timestamp": timestamp,
        "total_epochs_completed": len(metrics_history)
    }
    
    # Add step-level metrics if provided
    if step_metrics:
        training_summary["step_metrics"] = step_metrics
        training_summary["total_steps"] = len(step_metrics)
        
        # Calculate step-level statistics
        if step_metrics:
            step_losses = [s['loss'] for s in step_metrics]
            step_perplexities = [s['perplexity'] for s in step_metrics]
            step_tokens_per_sec = [s['tokens_per_second'] for s in step_metrics]
            step_gpu_util = [s['gpu_utilization'] for s in step_metrics]
            
            training_summary["step_level_stats"] = {
                "mean_step_loss": np.mean(step_losses),
                "std_step_loss": np.std(step_losses),
                "min_step_loss": np.min(step_losses),
                "max_step_loss": np.max(step_losses),
                "mean_step_perplexity": np.mean(step_perplexities),
                "mean_step_tokens_per_second": np.mean(step_tokens_per_sec),
                "mean_step_gpu_utilization": np.mean(step_gpu_util),
                "loss_improvement": step_losses[0] - step_losses[-1] if len(step_losses) > 1 else 0,
                "convergence_rate": (step_losses[0] - step_losses[-1]) / step_losses[0] * 100 if len(step_losses) > 1 and step_losses[0] > 0 else 0
            }
    
    # Save JSON
    try:
        with open(json_path, 'w') as f:
            json.dump(training_summary, f, indent=2, default=str)
        Logger(f"Saved detailed metrics to {json_path}")
    except Exception as e:
        Logger(f"Error saving JSON metrics: {e}")
    
    # Save CSV
    try:
        if metrics_history:
            df = pd.DataFrame(metrics_history)
            df.to_csv(csv_path, index=False)
            Logger(f"Saved CSV metrics to {csv_path}")
            
            # Also save a summary CSV
            summary_csv = f"{dataset_name}_summary_{timestamp}.csv"
            summary_path = os.path.join(metrics_dir, summary_csv)
            
            summary_data = {
                'dataset_name': [dataset_name],
                'model_dim': [lm_config.dim],
                'n_layers': [lm_config.n_layers],
                'use_moe': [lm_config.use_moe],
                'final_loss': [training_summary['final_performance']['final_loss']],
                'final_perplexity': [training_summary['final_performance']['final_perplexity']],
                'best_loss': [training_summary['final_performance']['best_loss']],
                'best_perplexity': [training_summary['final_performance']['best_perplexity']],
                'avg_tokens_per_second': [training_summary['final_performance']['avg_tokens_per_second']],
                'avg_gpu_utilization': [training_summary['final_performance']['avg_gpu_utilization']],
                'avg_gpu_memory_used_mb': [training_summary['final_performance']['avg_gpu_memory_used_mb']],
                'avg_cpu_memory_mb': [training_summary['final_performance']['avg_cpu_memory_mb']],
                'total_epochs': [len(metrics_history)],
                'timestamp': [timestamp]
            }
            
            # Add step-level summary if available
            if step_metrics and training_summary.get("step_level_stats"):
                summary_data.update({
                    'total_steps': [training_summary["total_steps"]],
                    'mean_step_loss': [training_summary["step_level_stats"]["mean_step_loss"]],
                    'std_step_loss': [training_summary["step_level_stats"]["std_step_loss"]],
                    'loss_improvement': [training_summary["step_level_stats"]["loss_improvement"]],
                    'convergence_rate': [training_summary["step_level_stats"]["convergence_rate"]]
                })
            
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_csv(summary_path, index=False)
            Logger(f"Saved summary metrics to {summary_path}")
            
    except Exception as e:
        Logger(f"Error saving CSV metrics: {e}")
    
    # Save step-level metrics as separate CSV for easy analysis
    if step_metrics:
        try:
            step_csv_filename = f"{dataset_name}_step_metrics_{timestamp}.csv"
            step_csv_path = os.path.join(metrics_dir, step_csv_filename)
            
            step_df = pd.DataFrame(step_metrics)
            step_df.to_csv(step_csv_path, index=False)
            Logger(f"Saved step-level metrics to {step_csv_path}")
            
            # Save every N steps during training for monitoring
            step_interval = getattr(args, 'step_save_interval', 100)
            if len(step_metrics) % step_interval == 0:
                intermediate_csv = f"{dataset_name}_steps_{len(step_metrics)}_{timestamp}.csv"
                intermediate_path = os.path.join(metrics_dir, intermediate_csv)
                step_df.to_csv(intermediate_path, index=False)
                Logger(f"Saved intermediate step metrics to {intermediate_path}")
                
        except Exception as e:
            Logger(f"Error saving step-level CSV metrics: {e}")


def train_epoch(epoch, model, train_loader, optimizer, scaler, args, lm_config, ctx, iter_per_epoch, dataset_name, wandb=None):
    """Train model for one epoch with enhanced metrics tracking."""
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()
    
    # Metrics tracking with system resources
    epoch_losses = []
    epoch_perplexities = []
    grad_norms = []
    throughput_tokens = []
    throughput_samples = []
    gpu_utilizations = []
    flops_utilizations = []
    
    # System resource metrics
    gpu_memory_used_mb = []
    gpu_memory_total_mb = []
    cpu_memory_mb = []
    
    # NEW: Step-level metrics collection
    step_metrics = []
    
    # Set sampler epoch for proper shuffling in DDP
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(epoch)
    
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        step_start_time = time.time()
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        
        # Get batch size and sequence length for throughput calculation
        batch_size = X.size(0)
        seq_len = X.size(1)

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        with ctx:
            res = model(X)
            loss = loss_fct(
                res.logits.view(-1, res.logits.size(-1)),
                Y.view(-1)
            ).view(Y.size())
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            if hasattr(res, 'aux_loss'):
                loss += res.aux_loss
            loss = loss / args.accumulation_steps

        # Scale loss and perform backward pass
        scaler.scale(loss).backward()

        # Initialize grad_norm for tracking
        grad_norm = 0.0
        
        # Only update weights after accumulation_steps
        if (step + 1) % args.accumulation_steps == 0:
            # Unscale gradients for clipping
            scaler.unscale_(optimizer)
            
            # Calculate and track gradient norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_norms.append(grad_norm.item())
            
            # Update parameters
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients
            optimizer.zero_grad(set_to_none=True)
        
        # Track metrics
        step_end_time = time.time()
        step_time = step_end_time - step_start_time
        
        # Calculate perplexity
        step_loss = loss.item() * args.accumulation_steps
        perplexity = math.exp(step_loss)
        epoch_losses.append(step_loss)
        epoch_perplexities.append(perplexity)
        
        # Calculate throughput metrics
        tokens_per_second = (batch_size * seq_len) / step_time
        samples_per_second = batch_size / step_time
        throughput_tokens.append(tokens_per_second)
        throughput_samples.append(samples_per_second)
        
        # Get system resource metrics
        system_metrics = get_system_metrics(args.local_rank if args.local_rank >= 0 else 0)
        gpu_memory_used_mb.append(system_metrics['gpu_memory_used_mb'])
        gpu_memory_total_mb.append(system_metrics['gpu_memory_total_mb'])
        cpu_memory_mb.append(system_metrics['cpu_memory_mb'])
        gpu_utilizations.append(system_metrics['gpu_utilization'])
        
        # FLOPS utilization
        theoretical_flops = calculate_flops(model, batch_size, seq_len, lm_config.n_layers)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            gpu_flops = torch.cuda.get_device_properties(args.local_rank if args.local_rank >= 0 else 0).multi_processor_count * 1e12
        else:
            gpu_flops = torch.cuda.get_device_properties(0).multi_processor_count * 1e12
        flops_utilization = (theoretical_flops / step_time) / gpu_flops
        flops_utilizations.append(flops_utilization)

        # NEW: Collect step-level metrics
        step_metric = {
            'epoch': epoch,
            'step': step,
            'global_step': epoch * iter_per_epoch + step,
            'dataset_name': dataset_name,
            'loss': step_loss,
            'perplexity': perplexity,
            'learning_rate': lr,
            'grad_norm': grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
            'tokens_per_second': tokens_per_second,
            'samples_per_second': samples_per_second,
            'step_time_seconds': step_time,
            'batch_size': batch_size,
            'sequence_length': seq_len,
            'gpu_utilization': system_metrics['gpu_utilization'],
            'gpu_memory_used_mb': system_metrics['gpu_memory_used_mb'],
            'gpu_memory_total_mb': system_metrics['gpu_memory_total_mb'],
            'cpu_memory_mb': system_metrics['cpu_memory_mb'],
            'flops_utilization': flops_utilization,
            'theoretical_flops': theoretical_flops,
            'aux_loss': res.aux_loss.item() if hasattr(res, 'aux_loss') else 0.0,
            'scaled_loss': loss.item(),
            'is_accumulation_step': (step + 1) % args.accumulation_steps == 0,
            'timestamp': time.time()
        }
        step_metrics.append(step_metric)

        # Save step metrics every N steps
        step_save_interval = getattr(args, 'step_save_interval', 100)
        if step > 0 and step % step_save_interval == 0:
            save_evaluation_metrics([], args, lm_config, dataset_name, step_metrics)

        # Log progress
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time
            eta_minutes = spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
            
            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iter_per_epoch}) '
                f'Dataset:{dataset_name} '
                f'loss:{step_loss:.3f} '
                f'perplexity:{perplexity:.3f} '
                f'lr:{lr:.8f} '
                f'tokens/s:{tokens_per_second:.1f} '
                f'samples/s:{samples_per_second:.1f} '
                f'GPU:{system_metrics["gpu_utilization"]:.1f}% '
                f'GPU_mem:{system_metrics["gpu_memory_used_mb"]:.0f}MB '
                f'ETA:{eta_minutes:.1f}min')

            if wandb is not None and is_main_process():
                wandb.log({
                    "loss": step_loss,
                    "perplexity": perplexity,
                    "lr": lr,
                    "epoch": epoch + step/iter_per_epoch,
                    "tokens_per_second": tokens_per_second,
                    "samples_per_second": samples_per_second,
                    "gpu_utilization": system_metrics['gpu_utilization'],
                    "gpu_memory_used_mb": system_metrics['gpu_memory_used_mb'],
                    "gpu_memory_total_mb": system_metrics['gpu_memory_total_mb'],
                    "cpu_memory_mb": system_metrics['cpu_memory_mb'],
                    "flops_utilization": flops_utilization,
                    "grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    "eta_minutes": eta_minutes,
                    "dataset_name": dataset_name
                })
    
    # Compute epoch-level metrics
    metrics = {
        "epoch": epoch + 1,
        "dataset_name": dataset_name,
        "mean_loss": np.mean(epoch_losses),
        "final_loss": epoch_losses[-1],
        "loss_variance": np.var(epoch_losses),
        "mean_perplexity": np.mean(epoch_perplexities),
        "final_perplexity": epoch_perplexities[-1],
        "mean_grad_norm": np.mean(grad_norms) if grad_norms else 0,
        "grad_norm_variance": np.var(grad_norms) if grad_norms else 0,
        "mean_tokens_per_second": np.mean(throughput_tokens),
        "mean_samples_per_second": np.mean(throughput_samples),
        "mean_gpu_utilization": np.mean(gpu_utilizations),
        "mean_flops_utilization": np.mean(flops_utilizations),
        "mean_gpu_memory_used_mb": np.mean(gpu_memory_used_mb),
        "mean_gpu_memory_total_mb": np.mean(gpu_memory_total_mb),
        "mean_cpu_memory_mb": np.mean(cpu_memory_mb),
        "epoch_duration_minutes": (time.time() - start_time) / 60,
        "step_metrics": step_metrics  # Include step metrics in epoch summary
    }
    
    # Log epoch-level metrics
    Logger(f"Epoch {epoch+1} completed on {dataset_name}. "
           f"Mean loss: {metrics['mean_loss']:.4f}, "
           f"Mean perplexity: {metrics['mean_perplexity']:.4f}, "
           f"Mean tokens/s: {metrics['mean_tokens_per_second']:.1f}, "
           f"Mean GPU utilization: {metrics['mean_gpu_utilization']:.1f}%, "
           f"Total steps: {len(step_metrics)}")
    
    if wandb is not None and is_main_process():
        wandb.log({
            "epoch": epoch + 1,
            "epoch_mean_loss": metrics['mean_loss'],
            "epoch_loss_variance": metrics['loss_variance'],
            "epoch_mean_perplexity": metrics['mean_perplexity'],
            "epoch_mean_grad_norm": metrics['mean_grad_norm'],
            "epoch_grad_norm_variance": metrics['grad_norm_variance'],
            "epoch_mean_tokens_per_second": metrics['mean_tokens_per_second'],
            "epoch_mean_samples_per_second": metrics['mean_samples_per_second'],
            "epoch_mean_gpu_utilization": metrics['mean_gpu_utilization'],
            "epoch_mean_flops_utilization": metrics['mean_flops_utilization'],
            "epoch_mean_gpu_memory_used_mb": metrics['mean_gpu_memory_used_mb'],
            "epoch_mean_gpu_memory_total_mb": metrics['mean_gpu_memory_total_mb'],
            "epoch_mean_cpu_memory_mb": metrics['mean_cpu_memory_mb'],
            "epoch_duration_minutes": metrics['epoch_duration_minutes'],
            "dataset_name": dataset_name,
            "total_steps_in_epoch": len(step_metrics)
        })
    
    # Save checkpoint with step metrics included
    save_checkpoint(model, optimizer, epoch, 0, args, lm_config, metrics, dataset_name)
    
    # Save epoch metrics including step data
    save_evaluation_metrics([metrics], args, lm_config, dataset_name, step_metrics)
    
    # Synchronize processes before returning
    if dist.is_initialized():
        dist.barrier()
    
    return metrics


def save_checkpoint(model, optimizer, epoch, step, args, lm_config, metrics, dataset_name):
    """Save model checkpoint with dataset name included."""
    if not is_main_process():
        return
        
    model.eval()
    moe_path = '_moe' if lm_config.use_moe else ''
    
    # Simple naming: pretrain_datasetname
    ckp_filename = f'pretrain_{dataset_name}_epoch{epoch}.pth'
    ckp = os.path.join(args.save_dir, ckp_filename)
    temp_ckp = f'{ckp}.tmp'

    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    
    # Enhanced checkpoint with more metadata
    checkpoint = {
        'model': state_dict,
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'args': args,
        'metrics': metrics,
        'model_config': {
            'dim': lm_config.dim,
            'n_layers': lm_config.n_layers,
            'max_seq_len': lm_config.max_seq_len,
            'use_moe': lm_config.use_moe
        },
        'dataset_name': dataset_name,
        'save_timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Use a safer saving approach with temporary files
    try:
        # Save to temporary file first
        torch.save(checkpoint, temp_ckp)
        
        # If successful, rename to final filename
        if os.path.exists(ckp):
            os.remove(ckp)
        os.rename(temp_ckp, ckp)
        
        # Also save latest version (for resuming) with dataset name
        latest_filename = f'pretrain_{dataset_name}_latest.pth'
        latest_ckp = os.path.join(args.save_dir, latest_filename)
        latest_temp = f'{latest_ckp}.tmp'
        torch.save(checkpoint, latest_temp)
        if os.path.exists(latest_ckp):
            os.remove(latest_ckp)
        os.rename(latest_temp, latest_ckp)
        
        Logger(f"Saved checkpoint at epoch {epoch+1} to {ckp}")
        
        # Save best model if this is the best performance so far
        if 'best_loss' not in save_checkpoint.__dict__:
            save_checkpoint.best_loss = float('inf')
            
        current_loss = metrics.get('mean_loss', float('inf'))
        if current_loss < save_checkpoint.best_loss:
            save_checkpoint.best_loss = current_loss
            best_filename = f'pretrain_{dataset_name}_best.pth'
            best_path = os.path.join(args.save_dir, best_filename)
            torch.save(checkpoint, best_path)
            Logger(f"Saved new best model with loss {current_loss:.4f} to {best_path}")
            
    except Exception as e:
        Logger(f"Error saving checkpoint: {e}")
        # Don't crash the training process on save error
        if os.path.exists(temp_ckp):
            try:
                os.remove(temp_ckp)
            except:
                pass
    
    model.train()


def compute_perplexity(loss):
    """Compute perplexity from cross-entropy loss."""
    if isinstance(loss, float):
        return math.exp(loss)  # Use math.exp for Python floats
    else:
        return torch.exp(loss) 


def calculate_flops(model, batch_size, seq_len, n_layers):
    """Estimate FLOPs for a transformer model."""
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model_params = model.module.params
    else:
        model_params = model.params
        
    hidden_size = model_params.dim
    vocab_size = model_params.vocab_size
    n_heads = model_params.n_heads
    
    # FLOPs for attention (Q, K, V projections + attention matrix multiply)
    attn_flops = 4 * batch_size * seq_len * hidden_size * hidden_size  # 4 for Q,K,V,O
    attn_flops += 2 * batch_size * n_heads * seq_len * seq_len * (hidden_size // n_heads)
    
    # FLOPs for feed-forward networks
    ff_flops = 8 * batch_size * seq_len * hidden_size * hidden_size  # Approximation for FFN
    
    # FLOPs for final projection to vocab
    proj_flops = batch_size * seq_len * hidden_size * vocab_size
    
    # Total FLOPs for the full model (n_layers * (attn + ffn) + final projection)
    total_flops = n_layers * (attn_flops + ff_flops) + proj_flops
    
    return total_flops


def train_epoch(epoch, model, train_loader, optimizer, scaler, args, lm_config, ctx, iter_per_epoch, dataset_name, wandb=None):
    """Train model for one epoch with enhanced metrics tracking."""
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()
    
    # Metrics tracking with system resources
    epoch_losses = []
    epoch_perplexities = []
    grad_norms = []
    throughput_tokens = []
    throughput_samples = []
    gpu_utilizations = []
    flops_utilizations = []
    
    # System resource metrics
    gpu_memory_used_mb = []
    gpu_memory_total_mb = []
    cpu_memory_mb = []
    
    # Set sampler epoch for proper shuffling in DDP
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(epoch)
    
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        step_start_time = time.time()
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        
        # Get batch size and sequence length for throughput calculation
        batch_size = X.size(0)
        seq_len = X.size(1)

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        with ctx:
            res = model(X)
            loss = loss_fct(
                res.logits.view(-1, res.logits.size(-1)),
                Y.view(-1)
            ).view(Y.size())
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            if hasattr(res, 'aux_loss'):
                loss += res.aux_loss
            loss = loss / args.accumulation_steps

        # Scale loss and perform backward pass
        scaler.scale(loss).backward()

        # Only update weights after accumulation_steps
        if (step + 1) % args.accumulation_steps == 0:
            # Unscale gradients for clipping
            scaler.unscale_(optimizer)
            
            # Calculate and track gradient norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_norms.append(grad_norm.item())
            
            # Update parameters
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients
            optimizer.zero_grad(set_to_none=True)
        
        # Track metrics
        step_end_time = time.time()
        step_time = step_end_time - step_start_time
        
        # Calculate perplexity
        perplexity = math.exp(loss.item() * args.accumulation_steps)
        epoch_losses.append(loss.item() * args.accumulation_steps)
        epoch_perplexities.append(perplexity)
        
        # Calculate throughput metrics
        tokens_per_second = (batch_size * seq_len) / step_time
        samples_per_second = batch_size / step_time
        throughput_tokens.append(tokens_per_second)
        throughput_samples.append(samples_per_second)
        
        # Get system resource metrics
        system_metrics = get_system_metrics(args.local_rank if args.local_rank >= 0 else 0)
        gpu_memory_used_mb.append(system_metrics['gpu_memory_used_mb'])
        gpu_memory_total_mb.append(system_metrics['gpu_memory_total_mb'])
        cpu_memory_mb.append(system_metrics['cpu_memory_mb'])
        gpu_utilizations.append(system_metrics['gpu_utilization'])
        
        # FLOPS utilization
        theoretical_flops = calculate_flops(model, batch_size, seq_len, lm_config.n_layers)
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            gpu_flops = torch.cuda.get_device_properties(args.local_rank if args.local_rank >= 0 else 0).multi_processor_count * 1e12  # Rough estimate
        else:
            gpu_flops = torch.cuda.get_device_properties(0).multi_processor_count * 1e12  # Rough estimate
        flops_utilization = (theoretical_flops / step_time) / gpu_flops
        flops_utilizations.append(flops_utilization)

        # Log progress
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time
            eta_minutes = spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
            
            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iter_per_epoch}) '
                f'Dataset:{dataset_name} '
                f'loss:{loss.item() * args.accumulation_steps:.3f} '
                f'perplexity:{perplexity:.3f} '
                f'lr:{optimizer.param_groups[-1]["lr"]:.8f} '
                f'tokens/s:{tokens_per_second:.1f} '
                f'samples/s:{samples_per_second:.1f} '
                f'GPU:{system_metrics["gpu_utilization"]:.1f}% '
                f'GPU_mem:{system_metrics["gpu_memory_used_mb"]:.0f}MB '
                f'ETA:{eta_minutes:.1f}min')

            if wandb is not None and is_main_process():
                wandb.log({
                    "loss": loss.item() * args.accumulation_steps,
                    "perplexity": perplexity.item(),
                    "lr": optimizer.param_groups[-1]['lr'],
                    "epoch": epoch + step/iter_per_epoch,
                    "tokens_per_second": tokens_per_second,
                    "samples_per_second": samples_per_second,
                    "gpu_utilization": system_metrics['gpu_utilization'],
                    "gpu_memory_used_mb": system_metrics['gpu_memory_used_mb'],
                    "gpu_memory_total_mb": system_metrics['gpu_memory_total_mb'],
                    "cpu_memory_mb": system_metrics['cpu_memory_mb'],
                    "flops_utilization": flops_utilization,
                    "grad_norm": grad_norm.item() if (step + 1) % args.accumulation_steps == 0 else 0,
                    "eta_minutes": eta_minutes,
                    "dataset_name": dataset_name
                })
    
    # Compute epoch-level metrics
    metrics = {
        "epoch": epoch + 1,
        "dataset_name": dataset_name,
        "mean_loss": np.mean(epoch_losses),
        "final_loss": epoch_losses[-1],
        "loss_variance": np.var(epoch_losses),
        "mean_perplexity": np.mean(epoch_perplexities),
        "final_perplexity": epoch_perplexities[-1],
        "mean_grad_norm": np.mean(grad_norms) if grad_norms else 0,
        "grad_norm_variance": np.var(grad_norms) if grad_norms else 0,
        "mean_tokens_per_second": np.mean(throughput_tokens),
        "mean_samples_per_second": np.mean(throughput_samples),
        "mean_gpu_utilization": np.mean(gpu_utilizations),
        "mean_flops_utilization": np.mean(flops_utilizations),
        "mean_gpu_memory_used_mb": np.mean(gpu_memory_used_mb),
        "mean_gpu_memory_total_mb": np.mean(gpu_memory_total_mb),
        "mean_cpu_memory_mb": np.mean(cpu_memory_mb),
        "epoch_duration_minutes": (time.time() - start_time) / 60
    }
    
    # Log epoch-level metrics
    Logger(f"Epoch {epoch+1} completed on {dataset_name}. "
           f"Mean loss: {metrics['mean_loss']:.4f}, "
           f"Mean perplexity: {metrics['mean_perplexity']:.4f}, "
           f"Mean tokens/s: {metrics['mean_tokens_per_second']:.1f}, "
           f"Mean GPU utilization: {metrics['mean_gpu_utilization']:.1f}%")
    
    if wandb is not None and is_main_process():
        wandb.log({
            "epoch": epoch + 1,
            "epoch_mean_loss": metrics['mean_loss'],
            "epoch_loss_variance": metrics['loss_variance'],
            "epoch_mean_perplexity": metrics['mean_perplexity'],
            "epoch_mean_grad_norm": metrics['mean_grad_norm'],
            "epoch_grad_norm_variance": metrics['grad_norm_variance'],
            "epoch_mean_tokens_per_second": metrics['mean_tokens_per_second'],
            "epoch_mean_samples_per_second": metrics['mean_samples_per_second'],
            "epoch_mean_gpu_utilization": metrics['mean_gpu_utilization'],
            "epoch_mean_flops_utilization": metrics['mean_flops_utilization'],
            "epoch_mean_gpu_memory_used_mb": metrics['mean_gpu_memory_used_mb'],
            "epoch_mean_gpu_memory_total_mb": metrics['mean_gpu_memory_total_mb'],
            "epoch_mean_cpu_memory_mb": metrics['mean_cpu_memory_mb'],
            "epoch_duration_minutes": metrics['epoch_duration_minutes'],
            "dataset_name": dataset_name
        })
    
    # Save checkpoint with dataset name
    save_checkpoint(model, optimizer, epoch, 0, args, lm_config, metrics, dataset_name)
    
    # Synchronize processes before returning
    if dist.is_initialized():
        dist.barrier()
    
    return metrics


def init_model(lm_config, args):
    """Initialize tokenizer and model."""
    tokenizer = AutoTokenizer.from_pretrained("model/mistral_tokenizer")
    model = TransformerLM(lm_config).to(args.device)
    
    # Log model size
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f'LLM Total Parameters: {total_params / 1e6:.3f} M')
    
    # Handle distributed setup for the model
    if dist.is_initialized():
        # For better performance, exclude position embeddings from DDP
        model._ddp_params_and_buffers_to_ignore = {"pos_cis"}
        
        # Set DDP bucket size for better communication optimization
        # Adjust based on your model and hardware
        bucket_size_mb = 25
        
        # Wrap model with DDP
        model = DistributedDataParallel(
            model, 
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False,  # Can improve performance
            bucket_cap_mb=bucket_size_mb,
            find_unused_parameters=False  # Set to True only if needed
        )
    
    return model, tokenizer


def load_checkpoint(model, optimizer, args, lm_config, dataset_name):
    """Load checkpoint if available, with dataset name support."""
    moe_path = '_moe' if lm_config.use_moe else ''
    
    # Try to load the latest checkpoint with dataset name
    latest_filename = f'pretrain_{dataset_name}_latest.pth'
    ckp_path = os.path.join(args.save_dir, latest_filename)
    
    # Fallback to old naming convention if new one doesn't exist
    if not os.path.exists(ckp_path):
        old_filename = f'pretrain_{lm_config.dim}{moe_path}.pth'
        ckp_path = os.path.join(args.save_dir, old_filename)
    
    if os.path.exists(ckp_path) and args.resume:
        Logger(f"Loading checkpoint from {ckp_path}")
        checkpoint = torch.load(ckp_path, map_location=args.device)
        
        if isinstance(model, DistributedDataParallel):
            model.module.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint['model'])
            
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        Logger(f"Resumed training from epoch {start_epoch}")
        
        # Load and log metrics if available
        if 'metrics' in checkpoint:
            metrics = checkpoint['metrics']
            Logger(f"Previous training metrics loaded. Last loss: {metrics.get('final_loss', 'N/A')}, "
                  f"Last perplexity: {metrics.get('final_perplexity', 'N/A')}")
        
        return start_epoch
    
    return 0


def main():
    parser = argparse.ArgumentParser(description="Pretraining")
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="Pretrain")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_iters", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--dim", default=768, type=int)
    parser.add_argument("--n_layers", default=16, type=int)
    parser.add_argument("--max_seq_len", default=1024, type=int)
    parser.add_argument("--use_moe", action="store_true")
    parser.add_argument("--data_path", type=str, default="dataset/structured_500M.jsonl")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    parser.add_argument("--lr_sensitivity_test", action="store_true", help="Run learning rate sensitivity analysis")
    args = parser.parse_args()

    # Extract dataset name from data path - simple approach
    dataset_name = Path(args.data_path).stem
    Logger(f"Using dataset name: {dataset_name}")

    # Initialize DDP
    is_ddp = setup_ddp()
    
    # Set local rank for DDP
    if is_ddp:
        args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        args.device = f"cuda:{args.local_rank}"
    
    # Set up directories
    args.save_dir = os.path.join(args.out_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Set seed for reproducibility
    seed = 42
    torch.manual_seed(seed)
    
    # Set up mixed precision context
    device_type = "cuda" if "cuda" in args.device else "cpu"
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=getattr(torch, args.dtype))
    
    # Initialize wandb for the main process only
    wandb = None
    if args.use_wandb and is_main_process():
        import wandb
        run_name = f"Pretrain-{dataset_name}-Dim{args.dim}-Layers{args.n_layers}-BS{args.batch_size}"
        if dist.is_initialized():
            run_name += f"-DDP{dist.get_world_size()}"
        
        wandb.init(project=args.wandb_project, name=run_name)
        wandb.config.update(args)
        wandb.config.update({"dataset_name": dataset_name})
    
    # Initialize model and tokenizer
    lm_config = LMConfig(dim=args.dim, n_layers=args.n_layers, max_seq_len=args.max_seq_len, use_moe=args.use_moe)
    model, tokenizer = init_model(lm_config, args)
    
    # Initialize optimizer and scaler
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    
    # Try to load checkpoint
    start_epoch = load_checkpoint(model, optimizer, args, lm_config, dataset_name)
    
    # Initialize dataset and dataloader
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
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
        sampler=train_sampler,
        persistent_workers=args.num_workers > 0
    )
    
    # Calculate iterations per epoch
    iter_per_epoch = len(train_loader)
    
    # Log training configuration
    if is_main_process():
        Logger(f"Starting training with configuration:")
        Logger(f"- Dataset: {dataset_name}")
        Logger(f"- Model dimension: {args.dim}")
        Logger(f"- Number of layers: {args.n_layers}")
        Logger(f"- Batch size: {args.batch_size}")
        Logger(f"- Learning rate: {args.learning_rate}")
        Logger(f"- Number of GPUs: {dist.get_world_size() if is_ddp else 1}")
        Logger(f"- Mixed precision: {args.dtype}")
        Logger(f"- Gradient accumulation steps: {args.accumulation_steps}")
        Logger(f"- Effective batch size: {args.batch_size * args.accumulation_steps * (dist.get_world_size() if is_ddp else 1)}")
    
    # Optionally run learning rate sensitivity analysis
    if args.lr_sensitivity_test and is_main_process():
        Logger("Running learning rate sensitivity analysis...")
        lr_values = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
        sensitivity_results = []
        
        # Create a test batch
        test_iter = iter(train_loader)
        X, Y, loss_mask = next(test_iter)
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        
        for lr in lr_values:
            # Reset model and optimizer
            if isinstance(model, DistributedDataParallel):
                test_model = model.module.__class__(lm_config).to(args.device)
            else:
                test_model = model.__class__(lm_config).to(args.device)
                
            test_optimizer = optim.AdamW(test_model.parameters(), lr=lr)
            
            # Forward pass
            with ctx:
                res = test_model(X)
                loss_fct = nn.CrossEntropyLoss(reduction='none')
                loss = loss_fct(
                    res.logits.view(-1, res.logits.size(-1)),
                    Y.view(-1)
                ).view(Y.size())
                loss = (loss * loss_mask).sum() / loss_mask.sum()
            
            # Backward pass
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(test_model.parameters(), args.grad_clip)
            test_optimizer.step()
            
            sensitivity_results.append({
                "lr": lr,
                "initial_loss": loss.item(),
                "grad_norm": grad_norm.item()
            })
            
            Logger(f"LR: {lr}, Initial Loss: {loss.item():.4f}, Grad Norm: {grad_norm.item():.4f}")
        
        # Log to wandb if enabled
        if wandb is not None:
            for result in sensitivity_results:
                wandb.log({
                    "lr_sensitivity_lr": result["lr"],
                    "lr_sensitivity_loss": result["initial_loss"],
                    "lr_sensitivity_grad_norm": result["grad_norm"]
                })
    
    # Training loop
    total_start_time = time.time()
    all_metrics = []
    try:
        for epoch in range(start_epoch, args.epochs):
            epoch_metrics = train_epoch(
                epoch=epoch,
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                args=args,
                lm_config=lm_config,
                ctx=ctx,
                iter_per_epoch=iter_per_epoch,
                dataset_name=dataset_name,
                wandb=wandb
            )
            all_metrics.append(epoch_metrics)
            
            # Calculate and log convergence metrics
            if epoch > 0 and is_main_process():
                loss_diff = all_metrics[epoch-1]['mean_loss'] - epoch_metrics['mean_loss']
                perplexity_diff = all_metrics[epoch-1]['mean_perplexity'] - epoch_metrics['mean_perplexity']
                convergence_rate = loss_diff / all_metrics[epoch-1]['mean_loss'] * 100
                
                Logger(f"Convergence metrics - Loss reduction: {loss_diff:.4f} ({convergence_rate:.2f}%), "
                      f"Perplexity reduction: {perplexity_diff:.4f}")
                
                if wandb is not None:
                    wandb.log({
                        "epoch": epoch + 1,
                        "convergence_rate": convergence_rate,
                        "loss_diff": loss_diff,
                        "perplexity_diff": perplexity_diff,
                    })
    except Exception as e:
        Logger(f"Error during training: {e}")
        raise
    finally:
        # Save final evaluation metrics
        if is_main_process() and len(all_metrics) > 0:
            save_evaluation_metrics(all_metrics, args, lm_config, dataset_name)
        
        # Clean up process group
        cleanup_ddp()
        
        # Log total training time and final report
        if is_main_process():
            total_training_time = time.time() - total_start_time
            Logger(f"Total Training Time: {total_training_time // 3600:.0f}h {total_training_time % 3600 // 60:.0f}m {total_training_time % 60:.0f}s")
            
            # Generate final training report
            if len(all_metrics) > 0:
                final_loss = all_metrics[-1]['mean_loss']
                final_perplexity = all_metrics[-1]['mean_perplexity']
                avg_tokens_per_second = np.mean([m['mean_tokens_per_second'] for m in all_metrics])
                avg_gpu_util = np.mean([m['mean_gpu_utilization'] for m in all_metrics])
                avg_gpu_memory = np.mean([m['mean_gpu_memory_used_mb'] for m in all_metrics])
                avg_cpu_memory = np.mean([m['mean_cpu_memory_mb'] for m in all_metrics])
                
                Logger(f"Final Training Report for {dataset_name}:")
                Logger(f"- Final Loss: {final_loss:.4f}")
                Logger(f"- Final Perplexity: {final_perplexity:.4f}")
                Logger(f"- Average Tokens/sec: {avg_tokens_per_second:.1f}")
                Logger(f"- Average GPU Utilization: {avg_gpu_util:.1f}%")
                Logger(f"- Average GPU Memory Usage: {avg_gpu_memory:.1f}MB")
                Logger(f"- Average CPU Memory Usage: {avg_cpu_memory:.1f}MB")
                Logger(f"- Total Epochs: {len(all_metrics)}")
                
                # Log final summary to wandb
                if wandb is not None:
                    wandb.log({
                        "final_loss": final_loss,
                        "final_perplexity": final_perplexity,
                        "avg_tokens_per_second": avg_tokens_per_second,
                        "avg_gpu_utilization": avg_gpu_util,
                        "avg_gpu_memory_mb": avg_gpu_memory,
                        "avg_cpu_memory_mb": avg_cpu_memory,
                        "total_epochs": len(all_metrics),
                        "total_training_time_hours": total_training_time / 3600
                    })
                    
                    # Finish wandb run
                    wandb.finish()


if __name__ == "__main__":
    main()