#train_full_sft.py

import os
import platform
import argparse
import time
import math
import warnings
import pandas as pd
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from contextlib import nullcontext
from datetime import timedelta

from model.model import TransformerLM
from model.LMConfig import LMConfig
from model.dataset import SFTDataset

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


def save_checkpoint(model, optimizer, epoch, step, args, lm_config):
    """Save model checkpoint."""
    if not is_main_process():
        return
        
    model.eval()
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp = f'{args.save_dir}/sft_{lm_config.dim}{moe_path}_epoch{epoch}.pth'
    temp_ckp = f'{ckp}.tmp'

    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    
    # Save optimizer state for resuming training
    checkpoint = {
        'model': state_dict,
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'args': args,
    }
    
    # Use a safer saving approach with temporary files
    try:
        # Save to temporary file first
        torch.save(checkpoint, temp_ckp)
        
        # If successful, rename to final filename
        import os
        if os.path.exists(ckp):
            os.remove(ckp)
        os.rename(temp_ckp, ckp)
        
        # Also save latest version (for resuming)
        latest_ckp = f'{args.save_dir}/sft_{lm_config.dim}{moe_path}.pth'
        latest_temp = f'{latest_ckp}.tmp'
        torch.save(checkpoint, latest_temp)
        if os.path.exists(latest_ckp):
            os.remove(latest_ckp)
        os.rename(latest_temp, latest_ckp)
        
        Logger(f"Saved checkpoint at epoch {epoch+1} to {ckp}")
    except Exception as e:
        Logger(f"Error saving checkpoint: {e}")
        # Don't crash the training process on save error
        if os.path.exists(temp_ckp):
            try:
                os.remove(temp_ckp)
            except:
                pass
    
    model.train()


def train_epoch(epoch, model, train_loader, optimizer, scaler, args, lm_config, ctx, iter_per_epoch, wandb=None):
    """Train model for one epoch."""
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()
    
    # Set sampler epoch for proper shuffling in DDP
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(epoch)
    
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)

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
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # Update parameters
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients
            optimizer.zero_grad(set_to_none=True)

        # Log progress
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time
            eta_minutes = spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
            
            Logger(
                f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iter_per_epoch}) '
                f'loss:{loss.item() * args.accumulation_steps:.3f} '
                f'lr:{optimizer.param_groups[-1]["lr"]:.8f} '
                f'ETA:{eta_minutes:.1f}min')

            if wandb is not None and is_main_process():
                wandb.log({
                    "loss": loss.item() * args.accumulation_steps,
                    "lr": optimizer.param_groups[-1]['lr'],
                    "epoch": epoch + step/iter_per_epoch,
                    "eta_minutes": eta_minutes
                })
    
    # Save checkpoint at the end of epoch
    save_checkpoint(model, optimizer, epoch, step, args, lm_config)
    
    # Synchronize processes before returning
    if dist.is_initialized():
        dist.barrier()


def init_model(lm_config, args):
    """Initialize tokenizer and model."""
    # Changed to Mistral tokenizer
    tokenizer = AutoTokenizer.from_pretrained("model/mistral_tokenizer")
    model = MiniMindLM(lm_config).to(args.device)
    
    # Load pretrained weights if available
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp = f'./out/pretrain_{lm_config.dim}{moe_path}.pth'
    
    if os.path.exists(ckp):
        Logger(f"Loading pretrained weights from {ckp}")
        checkpoint = torch.load(ckp, map_location=args.device)
        if 'model' in checkpoint:
            # Handle new checkpoint format
            model.load_state_dict(checkpoint['model'], strict=False)
        else:
            # Handle old checkpoint format
            model.load_state_dict(checkpoint, strict=False)
        Logger("Pretrained weights loaded successfully")
    else:
        Logger(f"No pretrained weights found at {ckp}, starting from scratch")
    
    # Log model size
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Logger(f'LLM Total Parameters: {total_params / 1e6:.3f} M')
    
    # Handle distributed setup for the model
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
            bucket_cap_mb=bucket_size_mb,
            find_unused_parameters=False
        )
    
    return model, tokenizer


def load_checkpoint(model, optimizer, args, lm_config):
    """Load checkpoint if available."""
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp_path = f'{args.save_dir}/sft_{lm_config.dim}{moe_path}.pth'
    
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
        return start_epoch
    
    return 0


def main():
    parser = argparse.ArgumentParser(description="MiniMind SFT Training")
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-SFT")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_iters", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--dim", default=768, type=int)
    parser.add_argument("--n_layers", default=16, type=int)
    parser.add_argument("--max_seq_len", default=1024, type=int)
    parser.add_argument("--use_moe", action="store_true")
    parser.add_argument("--data_path", type=str, default="dataset/sft_merged.jsonl")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    args = parser.parse_args()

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
    seed = 1337 + (dist.get_rank() if dist.is_initialized() else 0)
    torch.manual_seed(seed)
    
    # Set up mixed precision context
    device_type = "cuda" if "cuda" in args.device else "cpu"
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=getattr(torch, args.dtype))
    
    # Initialize wandb for the main process only
    wandb = None
    if args.use_wandb and is_main_process():
        import wandb
        run_name = f"MiniMind-SFT-Dim{args.dim}-Layers{args.n_layers}-BS{args.batch_size}"
        if dist.is_initialized():
            run_name += f"-DDP{dist.get_world_size()}"
        
        wandb.init(project=args.wandb_project, name=run_name)
        wandb.config.update(args)
    
    # Initialize model and tokenizer
    lm_config = LMConfig(dim=args.dim, n_layers=args.n_layers, max_seq_len=args.max_seq_len, use_moe=args.use_moe)
    model, tokenizer = init_model(lm_config, args)
    
    # Initialize optimizer and scaler
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    
    # Try to load checkpoint
    start_epoch = load_checkpoint(model, optimizer, args, lm_config)
    
    # Initialize dataset and dataloader
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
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
        Logger(f"- Model dimension: {args.dim}")
        Logger(f"- Number of layers: {args.n_layers}")
        Logger(f"- Batch size: {args.batch_size}")
        Logger(f"- Learning rate: {args.learning_rate}")
        Logger(f"- Number of GPUs: {dist.get_world_size() if is_ddp else 1}")
        Logger(f"- Mixed precision: {args.dtype}")
        Logger(f"- Gradient accumulation steps: {args.accumulation_steps}")
        Logger(f"- Effective batch size: {args.batch_size * args.accumulation_steps * (dist.get_world_size() if is_ddp else 1)}")
    
    # Training loop
    total_start_time = time.time()
    try:
        for epoch in range(start_epoch, args.epochs):
            train_epoch(
                epoch=epoch,
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                args=args,
                lm_config=lm_config,
                ctx=ctx,
                iter_per_epoch=iter_per_epoch,
                wandb=wandb
            )
    except Exception as e:
        Logger(f"Error during training: {e}")
        raise
    finally:
        # Clean up process group
        cleanup_ddp()
        
        # Log total training time
        if is_main_process():
            total_training_time = time.time() - total_start_time
            Logger(f"Total Training Time: {total_training_time // 3600:.0f}h {total_training_time % 3600 // 60:.0f}m {total_training_time % 60:.0f}s")
            
            # Close wandb
            if wandb is not None:
                wandb.finish()


if __name__ == "__main__":
    main()