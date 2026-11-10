import os
import torch
import torch.nn as nn
import argparse
import yaml
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# --- Imports ---
from dataset.vae_dataset import MotionDataset

from modules.motion_rvqvae import MotionVQVAE

from modules.FLAME.FLAME import FLAME
from utils.flame_loss import FLAMELoss

RESUME_PATH = None
# =====================================================================================
# Argument Parser
# =====================================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Distributed Training for Residual MotionVQVAE")

    parser.add_argument('--config', type=str, default='./config/motion_rvqvae_config.yaml')

    # --- RVQ Model Hyperparameters ---
    parser.add_argument('--vocab_size', type=int, default=384, help='Codebook size.')
    parser.add_argument('--num_quantizers', type=int, default=8, help='RVQ depth.')

    # Common
    parser.add_argument('--z_channels', type=int, default=320, help='Latent dimension.')
    parser.add_argument('--ch', type=int, default=160, help='Base channels.')
    parser.add_argument('--num_res_blocks', type=int, default=4, help='Number of residual blocks in encoder/decoder.')
    parser.add_argument('--dropout', type=float, default=0.03)
    parser.add_argument('--beta', type=float, default=0.25, help='Commitment loss weight.')
    parser.add_argument('--temporal_group_size', type=int, default=5, help='Temporal grouping size (e.g., 25 frames -> 5 groups).')
    parser.add_argument('--test_mode', type=bool, default=False, help='Test mode for inference only.')

    parser.add_argument('--resume_checkpoint', type=str, default=RESUME_PATH)

    # --- Data ---
    parser.add_argument('--data_root_dir', type=str)
    parser.add_argument('--motion_dim', type=int, default=58)
    parser.add_argument('--chunk_len', type=int, default=25)
    parser.add_argument('--sampling_step', type=int, default=20, help='Sampling step for chunks (default: 20 for efficiency)')

    # --- Training ---
    parser.add_argument('--num_epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_path', type=str, default='./checkpoints')
    parser.add_argument('--save_checkpoint_per_epoch', type=int, default=1)

    # --- Loss Weights ---
    parser.add_argument('--lambda_recon', type=float, default=1.0)
    parser.add_argument('--lambda_vq', type=float, default=1.0)
    parser.add_argument('--lambda_lips', type=float, default=100000.0)
    parser.add_argument('--lambda_face', type=float, default=100000.0)
    parser.add_argument('--lambda_vel', type=float, default=100.0)
    parser.add_argument('--lambda_smooth', type=float, default=100.0)
    parser.add_argument('--lambda_pose_jaw_eyelid', type=float, default=1000.0)
    parser.add_argument('--lambda_boundary', type=float, default=20.0)
    parser.add_argument('--lambda_boundary_vel', type=float, default=10.0)
    parser.add_argument('--prev_chunk_loss_weight', type=float, default=0.3)

    # Codebook Reset
    parser.add_argument('--reset_interval', type=int, default=2000, help='Steps between codebook resets (increased for temporal grouping)')
    parser.add_argument('--reset_threshold', type=float, default=1.0, help='Threshold for determining unused codes')

    args = parser.parse_args()

    # Load YAML - Config file values override argparse defaults
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        for params in config.values():
            if isinstance(params, dict):
                for key, value in params.items():
                    # Always use config value if it exists, regardless of argparse default
                    setattr(args, key, value)
    return args


def setup_ddp(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356'
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    dist.destroy_process_group()


def compute_boundary_losses(rec_prev: torch.Tensor, rec_curr: torch.Tensor, valid_mask: torch.Tensor = None):
    """
    rec_prev, rec_curr: [B, T, D]
    valid_mask: [B], 1 for valid boundary pair, 0 for ignored pair.
    """
    pos_err = torch.abs(rec_prev[:, -1, :] - rec_curr[:, 0, :]).mean(dim=-1)

    prev_vel = rec_prev[:, -1, :] - rec_prev[:, -2, :]
    curr_vel = rec_curr[:, 1, :] - rec_curr[:, 0, :]
    vel_err = torch.abs(prev_vel - curr_vel).mean(dim=-1)

    if valid_mask is None:
        return pos_err.mean(), vel_err.mean()

    valid_mask = valid_mask.float()
    denom = valid_mask.sum().clamp_min(1.0)
    pos_loss = (pos_err * valid_mask).sum() / denom
    vel_loss = (vel_err * valid_mask).sum() / denom
    return pos_loss, vel_loss


def train(rank, world_size, args):
    setup_ddp(rank, world_size)
    device = torch.device(f"cuda:{rank}")

    flame_model = FLAME().to(device)

    # 1. Dataset
    dataset = MotionDataset(
        root_dir=args.data_root_dir,
        chunk_len=args.chunk_len,
        motion_dim=args.motion_dim,
        sampling_step=args.sampling_step
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )

    # 2. Model Init (Unified VQVAE with temporal grouping)
    model = MotionVQVAE(
        vocab_size=args.vocab_size,
        num_quantizers=args.num_quantizers,
        z_channels=args.z_channels,
        ch=args.ch,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
        beta=args.beta,
        test_mode=args.test_mode,
        temporal_group_size=args.temporal_group_size  # Use config value instead of hardcoded
    ).to(device)

    # 3. Optim
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    reconstruction_loss_fn = nn.MSELoss()
    flame_loss_fn = FLAMELoss(flame_model=flame_model, device=device)

    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.learning_rate * 0.1)

    # 4. Resume
    start_epoch = 0
    if args.resume_checkpoint and os.path.isfile(args.resume_checkpoint):
        checkpoint = torch.load(args.resume_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if rank == 0:
            print(f"Resumed from epoch {start_epoch}")

    model = DDP(model, device_ids=[rank])

    if rank == 0:
        writer = SummaryWriter(os.path.join(args.save_path, 'logs'))
        print("=" * 80)
        print("Model Configuration:")
        print(f"  - Model: Unified RVQ with Temporal Grouping")
        print(f"  - Quantizers: {args.num_quantizers}")
        print(f"  - Vocab Size: {args.vocab_size}")
        print(f"  - z_channels: {args.z_channels}")
        print(f"  - Base Channels: {args.ch}")
        print(f"  - Num Res Blocks: {args.num_res_blocks}")
        print(f"  - Temporal Group Size: {args.temporal_group_size}")
        print(f"  - Dropout: {args.dropout}")
        print(f"  - Beta (VQ commitment): {args.beta}")
        print(f"  - Reset Interval: {args.reset_interval}")
        print(f"  - Reset Threshold: {args.reset_threshold}")
        print("=" * 80)

    # 5. Training Loop
    global_step = 0
    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        sampler.set_epoch(epoch)

        if rank == 0:
            iterator = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}", dynamic_ncols=True)
        else:
            iterator = train_loader

        epoch_losses = {
            'total': 0.0,
            'recon': 0.0,
            'vq': 0.0,
            'lips': 0.0,
            'face': 0.0,
            'vel': 0.0,
            'smooth': 0.0,
            'pose_jaw_eyelid': 0.0,
            'boundary': 0.0,
            'boundary_vel': 0.0,
        }
        num_batches = 0

        for batch in iterator:
            prev_motion = batch['prev_motion_chunk'].to(device)
            curr_motion = batch['curr_motion_chunk'].to(device)

            if 'is_first_chunk' in batch:
                valid_boundary_mask = (~batch['is_first_chunk'].to(device).bool()).float()
            else:
                valid_boundary_mask = torch.ones(prev_motion.shape[0], device=device)

            # Forward Pass
            rec_prev, _, vq_loss_prev = model(prev_motion)
            rec_curr, _, vq_loss_curr = model(curr_motion)

            # --- Compute Losses ---
            recon_loss_prev = reconstruction_loss_fn(rec_prev, prev_motion)
            recon_loss_curr = reconstruction_loss_fn(rec_curr, curr_motion)

            # FLAME-based losses for better motion quality
            lips_prev, face_prev, vel_prev, smooth_prev, pose_prev = flame_loss_fn(rec_prev, prev_motion)
            lips_curr, face_curr, vel_curr, smooth_curr, pose_curr = flame_loss_fn(rec_curr, curr_motion)

            boundary_loss, boundary_vel_loss = compute_boundary_losses(
                rec_prev=rec_prev,
                rec_curr=rec_curr,
                valid_mask=valid_boundary_mask,
            )

            # Weighted Sum
            prev_w = args.prev_chunk_loss_weight
            recon_loss = recon_loss_curr + prev_w * recon_loss_prev
            vq_loss = vq_loss_curr + prev_w * vq_loss_prev
            lips_loss = lips_curr + prev_w * lips_prev
            face_loss = face_curr + prev_w * face_prev
            vel_loss = vel_curr + prev_w * vel_prev
            smooth_loss = smooth_curr + prev_w * smooth_prev
            pose_jaw_eyelid_loss = pose_curr + prev_w * pose_prev

            total_loss = (
                args.lambda_recon * recon_loss +
                args.lambda_vq * vq_loss +
                args.lambda_lips * lips_loss +
                args.lambda_face * face_loss +
                args.lambda_vel * vel_loss +
                args.lambda_smooth * smooth_loss +
                args.lambda_pose_jaw_eyelid * pose_jaw_eyelid_loss +
                args.lambda_boundary * boundary_loss +
                args.lambda_boundary_vel * boundary_vel_loss
            )

            # --- Backward Pass ---
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # --- Accumulate epoch losses ---
            epoch_losses['total'] += total_loss.item()
            epoch_losses['recon'] += recon_loss.item()
            epoch_losses['vq'] += vq_loss.item()
            epoch_losses['lips'] += lips_loss.item()
            epoch_losses['face'] += face_loss.item()
            epoch_losses['vel'] += vel_loss.item()
            epoch_losses['smooth'] += smooth_loss.item()
            epoch_losses['pose_jaw_eyelid'] += pose_jaw_eyelid_loss.item()
            epoch_losses['boundary'] += boundary_loss.item()
            epoch_losses['boundary_vel'] += boundary_vel_loss.item()
            num_batches += 1

            # --- Codebook Reset (Unified) ---
            if global_step % args.reset_interval == 0 and global_step > 0:
                model_ref = model.module
                with torch.no_grad():
                    # Prepare input for reset trigger
                    # First apply temporal grouping
                    motion_grouped = model_ref._reshape_to_groups(curr_motion)
                    # Then normalize
                    normed = model_ref.norm(motion_grouped)
                    # Encode
                    z = model_ref.quant_conv(model_ref.encoder(normed))
                    # Reset unused codes
                    n_reset = model_ref.quantize.reset_codes(z)

                    if rank == 0 and n_reset > 0:
                        print(f"\n[Step {global_step}] Reset Codes: {n_reset}")

            # --- Logging ---
            if rank == 0:
                # Prepare progress bar display
                postfix_dict = {
                    'Total': f"{total_loss.item():.4f}",
                    'Recon': f"{args.lambda_recon * recon_loss.item():.4f}",
                    'VQ': f"{args.lambda_vq * vq_loss.item():.4f}",
                    'Lips': f"{args.lambda_lips * lips_loss.item():.4f}",
                    'Face': f"{args.lambda_face * face_loss.item():.4f}",
                    'PJE': f"{args.lambda_pose_jaw_eyelid * pose_jaw_eyelid_loss.item():.4f}",
                    'Bnd': f"{args.lambda_boundary * boundary_loss.item():.4f}",
                }
                iterator.set_postfix(postfix_dict)

                # TensorBoard logging (every 50 steps)
                if global_step % 50 == 0:
                    # Weighted loss components (for visualization)
                    writer.add_scalar('Loss_Weighted/recon', args.lambda_recon * recon_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/vq', args.lambda_vq * vq_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/lips', args.lambda_lips * lips_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/face', args.lambda_face * face_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/vel', args.lambda_vel * vel_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/smooth', args.lambda_smooth * smooth_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/pose_jaw_eyelid', args.lambda_pose_jaw_eyelid * pose_jaw_eyelid_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/boundary', args.lambda_boundary * boundary_loss.item(), global_step)
                    writer.add_scalar('Loss_Weighted/boundary_vel', args.lambda_boundary_vel * boundary_vel_loss.item(), global_step)

            # Increment global step
            global_step += 1

        # --- Epoch Summary ---
        if rank == 0:
            avg_total_loss = epoch_losses['total'] / num_batches
            avg_recon_loss = epoch_losses['recon'] / num_batches
            avg_vq_loss = epoch_losses['vq'] / num_batches
            avg_lips_loss = epoch_losses['lips'] / num_batches
            avg_face_loss = epoch_losses['face'] / num_batches
            avg_vel_loss = epoch_losses['vel'] / num_batches
            avg_smooth_loss = epoch_losses['smooth'] / num_batches
            avg_pose_jaw_eyelid_loss = epoch_losses['pose_jaw_eyelid'] / num_batches
            avg_boundary_loss = epoch_losses['boundary'] / num_batches
            avg_boundary_vel_loss = epoch_losses['boundary_vel'] / num_batches

            # Log epoch averages to TensorBoard
            writer.add_scalar('Epoch/total_loss', avg_total_loss, epoch)
            writer.add_scalar('Epoch/recon_loss', avg_recon_loss, epoch)
            writer.add_scalar('Epoch/vq_loss', avg_vq_loss, epoch)
            writer.add_scalar('Epoch/lips_loss', avg_lips_loss, epoch)
            writer.add_scalar('Epoch/face_loss', avg_face_loss, epoch)
            writer.add_scalar('Epoch/vel_loss', avg_vel_loss, epoch)
            writer.add_scalar('Epoch/smooth_loss', avg_smooth_loss, epoch)
            writer.add_scalar('Epoch/pose_jaw_eyelid_loss', avg_pose_jaw_eyelid_loss, epoch)
            writer.add_scalar('Epoch/boundary_loss', avg_boundary_loss, epoch)
            writer.add_scalar('Epoch/boundary_vel_loss', avg_boundary_vel_loss, epoch)
            writer.add_scalar('Epoch/learning_rate', optimizer.param_groups[0]['lr'], epoch)

            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1} Summary:")
            print(f"  Avg Total Loss:         {avg_total_loss:.4f}")
            print(f"  Avg Recon Loss:         {avg_recon_loss:.4f}")
            print(f"  Avg VQ Loss:            {avg_vq_loss:.4f}")
            print(f"  Avg Lips Loss:          {avg_lips_loss:.4f}")
            print(f"  Avg Face Loss:          {avg_face_loss:.4f}")
            print(f"  Avg Vel Loss:           {avg_vel_loss:.4f}")
            print(f"  Avg Smooth Loss:        {avg_smooth_loss:.4f}")
            print(f"  Avg Pose/Jaw/Eyelid:    {avg_pose_jaw_eyelid_loss:.4f}")
            print(f"  Avg Boundary Loss:      {avg_boundary_loss:.4f}")
            print(f"  Avg Boundary Vel Loss:  {avg_boundary_vel_loss:.4f}")
            print(f"  Learning Rate:          {optimizer.param_groups[0]['lr']:.6f}")
            print(f"{'='*80}\n")

        # --- Learning Rate Scheduler Step ---
        scheduler.step()

        # --- Save Checkpoint ---
        if rank == 0 and (epoch + 1) % args.save_checkpoint_per_epoch == 0:
            os.makedirs(args.save_path, exist_ok=True)
            checkpoint_path = os.path.join(args.save_path, f"rvqvae_epoch_{epoch+1}.pth")

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'args': vars(args),
            }, checkpoint_path)

            print(f"Checkpoint saved to {checkpoint_path}\n")

    # --- 8. Save Final Model ---
    if rank == 0:
        os.makedirs(args.save_path, exist_ok=True)
        final_model_path = os.path.join(args.save_path, "rvqvae_final.pth")

        torch.save({
            'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'args': vars(args),
        }, final_model_path)

        writer.close()
        print(f"\n{'='*80}")
        print(f"Training finished. Final model saved to {final_model_path}")
        print(f"{'='*80}\n")

    # --- 9. Cleanup DDP ---
    cleanup_ddp()


if __name__ == "__main__":
    args = parse_args()
    world_size = torch.cuda.device_count()
    if world_size > 1:
        import torch.multiprocessing as mp
        mp.spawn(train, args=(world_size, args), nprocs=world_size, join=True)
    else:
        train(0, 1, args)
