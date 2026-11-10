'bash run_deepspeed.sh 0,1,2,3 1 stage2\n\n    bash run_deepspeed.sh 0,1,2,3,4,5,6,7 2 stage2 lora_checkpoints/stage1-final\n\n    bash run_deepspeed.sh 0 3 stage2\n\n\ntensorboard --logdir=lora_checkpoints/logs_stage1_20251130_100139 --port=6060'

import os
import argparse
import torch
import deepspeed

# 🔥 Fix tokenizer parallelism conflict with multi-worker DataLoader
# This prevents deadlocks when forking worker processes after tokenizer initialization
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from peft import LoraConfig as PeftLoraConfig
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import time
import json
import gc

from lora_finetune.training_config import TrainingConfig
from lora_finetune.data_utils import LoraFinetuneDataset, collate_fn
from lora_finetune.model_utils_rvq import load_model_for_staged_lora_training, get_trainable_parameters


def print_gpu_memory(prefix="", rank=0, is_main_process=True):
    ''
    if not is_main_process or not torch.cuda.is_available():
        return

    allocated = torch.cuda.memory_allocated(rank) / 1024**3
    reserved = torch.cuda.memory_reserved(rank) / 1024**3
    max_allocated = torch.cuda.max_memory_allocated(rank) / 1024**3
    print(f"{prefix} GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Max: {max_allocated:.2f}GB")


def cleanup_memory():
    ''
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def get_ds_config(config_path, config: TrainingConfig, world_size: int, num_training_steps: int = None):
    ''
    with open(config_path, 'r') as f:
        ds_config = json.load(f)

    ds_config["train_micro_batch_size_per_gpu"] = config.batch_size
    ds_config["gradient_accumulation_steps"] = config.gradient_accumulation_steps
    ds_config["train_batch_size"] = config.batch_size * config.gradient_accumulation_steps * world_size

    if "optimizer" in ds_config and ds_config["optimizer"]["params"]["lr"] == "auto":
        ds_config["optimizer"]["params"]["lr"] = config.learning_rate
    if "optimizer" in ds_config and ds_config["optimizer"]["params"]["weight_decay"] == "auto":
        ds_config["optimizer"]["params"]["weight_decay"] = config.weight_decay

    if "scheduler" in ds_config:
        if "warmup_num_steps" in ds_config["scheduler"]["params"] and ds_config["scheduler"]["params"]["warmup_num_steps"] == "auto":
            ds_config["scheduler"]["params"]["warmup_num_steps"] = config.warmup_steps

        if "total_num_steps" in ds_config["scheduler"]["params"] and ds_config["scheduler"]["params"]["total_num_steps"] == "auto":
            if num_training_steps is not None:
                ds_config["scheduler"]["params"]["total_num_steps"] = num_training_steps

    return ds_config


def train(config: TrainingConfig, stage: int = 1, zero_stage: str = "stage2", prev_checkpoint: str = None, resume_from: str = None):
    'Args:'

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    is_main_process = (rank == 0)

    torch.cuda.empty_cache()

    if is_main_process:
        print(f"Starting DeepSpeed training with ZeRO {zero_stage}")
        print(f"World size: {world_size} GPUs")
        print(f"Training Stage: {stage}")
        if resume_from:
            print(f"⚡ Resuming from checkpoint: {resume_from}")
        elif prev_checkpoint:
            print(f"Loading previous stage checkpoint from: {prev_checkpoint}")

    if stage == 1:
        peft_lora_config = None
        if is_main_process:
            print("Stage 1: No LoRA needed (only training Connector)")
    else:
        peft_lora_config = PeftLoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.lora_alpha,
            lora_dropout=config.lora.lora_dropout,
            target_modules=config.lora.target_modules,
            bias="none",
            task_type="CAUSAL_LM"
        )

    model = load_model_for_staged_lora_training(
        config,
        peft_lora_config,
        stage,
        device='cpu',
        resume_from=resume_from,
        prev_checkpoint=prev_checkpoint
    )

    if stage in [2, 3]:
        if hasattr(model.llm, 'gradient_checkpointing_enable'):
            if is_main_process:
                print("\n✓ Enabling gradient checkpointing for LLM to save memory...")
            model.llm.gradient_checkpointing_enable()

        if is_main_process:
            print("✓ Enabling input gradients for LoRA training...")
        model.enable_input_require_grads()
    else:
        if is_main_process:
            print("\n✓ Stage 1: Skipping gradient checkpointing (not needed for Connector-only training)")

    tokenizer = model.llm_tokenizer
    dataset = LoraFinetuneDataset(
        config.dataset_path,
        tokenizer,
        config.audio_tokenizer_path,
        max_samples=config.max_samples
    )

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )

    steps_per_epoch = len(dataloader)
    num_training_steps = steps_per_epoch * config.num_epochs
    optimizer_steps_per_epoch = steps_per_epoch // config.gradient_accumulation_steps
    total_optimizer_steps = optimizer_steps_per_epoch * config.num_epochs

    if is_main_process:
        print(f"\nTraining steps calculation:")
        print(f"  Dataloader batches per epoch: {steps_per_epoch}")
        print(f"  Optimizer steps per epoch: {optimizer_steps_per_epoch}")
        print(f"  Total optimizer steps: {total_optimizer_steps}")
        print(f"  Total micro-batch steps (for scheduler): {num_training_steps}")
        print(f"  Warmup steps: {config.warmup_steps} ({config.warmup_steps/total_optimizer_steps*100:.1f}%)")

    ds_config_path = f"deepspeed_config_{zero_stage}.json"
    ds_config = get_ds_config(ds_config_path, config, world_size, num_training_steps)

    if config.use_separate_lr and stage == 2:
        from lora_finetune.model_utils_rvq import get_trainable_parameters_grouped

        param_groups = get_trainable_parameters_grouped(model)

        model_parameters = [
            {
                'params': param_groups['llm'],
                'lr': config.learning_rate,
            },
            {
                'params': param_groups['connector'],
                'lr': config.connector_learning_rate,
            }
        ]


        if is_main_process:
            print(f"\n=== Separate Learning Rates (Stage {stage}) ===")
            print(f"  LLM LoRA parameters: {len(param_groups['llm'])} tensors")
            print(f"  LLM LR: {config.learning_rate}")
            print(f"  Connector parameters: {len(param_groups['connector'])} tensors")
            print(f"  Connector LR: {config.connector_learning_rate}")
    else:
        model_parameters = get_trainable_parameters(model)

        if is_main_process and stage == 2:
            print(f"\n=== Unified Learning Rate (Stage {stage}) ===")
            print(f"  All parameters use LR: {config.learning_rate}")

    model_engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model_parameters,
        config=ds_config
    )

    cleanup_memory()

    if is_main_process:
        print(f"\nDeepSpeed initialized with ZeRO {zero_stage}")
        if ds_config.get('bf16', {}).get('enabled', False):
            print(f"Precision: BFloat16")
        elif ds_config.get('fp16', {}).get('enabled', False):
            print(f"Precision: Float16")
        else:
            print(f"Precision: Float32")
        print(f"Epochs: {config.num_epochs}")
        print(f"Batch size per GPU: {config.batch_size}")
        print(f"Gradient accumulation steps: {config.gradient_accumulation_steps}")
        print(f"Effective batch size: {config.batch_size * world_size * config.gradient_accumulation_steps}")
        print_gpu_memory("\n[After Model Init]", local_rank, is_main_process)

    # 6. TensorBoard
    writer = None
    if is_main_process:
        log_dir = os.path.join(
            config.output_dir,
            f"logs_stage{stage}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logs will be saved to: {log_dir}")

    global_step = 0
    start_epoch = 0

    has_deepspeed_checkpoint = False
    if resume_from and os.path.exists(os.path.join(resume_from, "latest")):
        latest_file = os.path.join(resume_from, "latest")
        with open(latest_file, 'r') as f:
            latest_tag = f.read().strip()

        checkpoint_dir = os.path.join(resume_from, latest_tag)
        if os.path.exists(checkpoint_dir):
            has_deepspeed_checkpoint = True

    if has_deepspeed_checkpoint:
        if is_main_process:
            print(f"\n{'='*60}")
            print(f"Loading DeepSpeed checkpoint from: {resume_from}")

        _, client_state = model_engine.load_checkpoint(resume_from)

        if client_state is not None:
            global_step = client_state.get('global_step', 0)
            start_epoch = client_state.get('epoch', 0)

            if is_main_process:
                print(f"✓ DeepSpeed checkpoint loaded successfully!")
                print(f"  - Resumed from epoch: {start_epoch}")
                print(f"  - Resumed from global_step: {global_step}")
                print(f"  - Current learning rate: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"{'='*60}\n")
        else:
            if is_main_process:
                print(f"⚠️  No client state found, starting from scratch")
    elif resume_from:
        if is_main_process:
            print(f"\n{'='*60}")
            print(f"⚠️  No complete DeepSpeed checkpoint found at {resume_from}")
            print(f"    (Only LoRA weights loaded, training starts from epoch 0)")
            print(f"    This is normal when training new Connector with existing LoRA weights")
            print(f"{'='*60}\n")

    model_engine.train()
    for epoch in range(start_epoch, config.num_epochs):
        sampler.set_epoch(epoch)

        epoch_loss = 0.0
        num_batches = 0

        if is_main_process:
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.num_epochs}")
        else:
            progress_bar = dataloader

        target_dtype = model_engine.module.llm.dtype

        for step, batch in enumerate(progress_bar):
            try:
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        if v.dtype in [torch.float32, torch.float16, torch.bfloat16]:
                            batch[k] = v.to(device=model_engine.local_rank, dtype=target_dtype, non_blocking=True)
                        else:
                            batch[k] = v.to(device=model_engine.local_rank, non_blocking=True)

                training_progress = (epoch + step / len(dataloader)) / config.num_epochs
                batch['training_progress'] = training_progress

                outputs = model_engine(**batch)

                loss = outputs.loss

                if loss is None:
                    if is_main_process:
                        print(f"Warning: Loss is None at step {step}. Skipping.")
                    continue

                llm_accuracy = 0.0
                eot_accuracy = 0.0
                total_valid_tokens = 0
                total_eot_tokens = 0
                if hasattr(outputs, 'logits') and 'labels' in batch:
                    with torch.no_grad():
                        logits = outputs.logits
                        labels = batch['labels']
                        predictions = torch.argmax(logits, dim=-1)

                        valid_mask = (labels != -100)
                        shifted_predictions = predictions[:, :-1]
                        shifted_labels = labels[:, 1:]
                        shifted_mask = valid_mask[:, 1:]

                        correct = (shifted_predictions == shifted_labels) & shifted_mask
                        total_correct = correct.sum().item()
                        total_valid_tokens = shifted_mask.sum().item()

                        if total_valid_tokens > 0:
                            llm_accuracy = total_correct / total_valid_tokens

                        eot_token_id = model_engine.module.eos_token_id
                        eot_mask = (shifted_labels == eot_token_id) & shifted_mask
                        total_eot_tokens = eot_mask.sum().item()
                        if total_eot_tokens > 0:
                            eot_correct = (shifted_predictions == shifted_labels) & eot_mask
                            eot_accuracy = eot_correct.sum().item() / total_eot_tokens

                model_engine.backward(loss)

                total_loss = loss.detach().item()
                epoch_loss += total_loss
                num_batches += 1

                if (step + 1) % config.gradient_accumulation_steps == 0:
                    model_engine.step()
                    global_step += 1

                if is_main_process:
                    postfix_dict = {"total": f"{total_loss:.4f}"}

                    motion_loss_value = None
                    llm_loss_value = None

                    if stage in [1, 2] and model_engine.module.stats is not None:
                        stats = model_engine.module.stats
                        if 'loss' in stats:
                            motion_loss_value = stats['loss']
                            if motion_loss_value > 0:
                                postfix_dict["motion"] = f"{motion_loss_value:.4f}"
                            else:
                                postfix_dict["motion"] = "0.0(skip)"

                        if 'expr_acc' in stats and 'pose_acc' in stats:
                            postfix_dict["expr_acc"] = f"{stats['expr_acc']*100:.1f}%"
                            postfix_dict["pose_acc"] = f"{stats['pose_acc']*100:.1f}%"
                        elif 'acc_overall' in stats:
                            postfix_dict["m_acc"] = f"{stats['acc_overall']*100:.1f}%"

                    if stage == 2:
                        # Stage 2: total = llm + motion_loss_weight * motion
                        if motion_loss_value is not None:
                            llm_loss_value = total_loss - model_engine.module.motion_loss_weight * motion_loss_value
                            postfix_dict["llm"] = f"{llm_loss_value:.4f}"
                        postfix_dict["llm_acc"] = f"{llm_accuracy*100:.1f}%"
                    elif stage == 3:
                        llm_loss_value = total_loss
                        postfix_dict["llm"] = f"{llm_loss_value:.4f}"
                        postfix_dict["llm_acc"] = f"{llm_accuracy*100:.1f}%"

                    progress_bar.set_postfix(**postfix_dict)

                    if global_step % 10 == 0 and writer is not None:
                        writer.add_scalar("Train/TotalLoss", total_loss, global_step)
                        writer.add_scalar("Train/LLM_Accuracy", llm_accuracy, global_step)
                        writer.add_scalar("Train/ValidTokens", total_valid_tokens, global_step)
                        writer.add_scalar("Train/LearningRate", optimizer.param_groups[0]['lr'], global_step)

                        if total_eot_tokens > 0:
                            writer.add_scalar("Train/EOT_Accuracy", eot_accuracy, global_step)
                            writer.add_scalar("Train/EOT_Tokens_Count", total_eot_tokens, global_step)

                        if llm_loss_value is not None:
                            writer.add_scalar("Train/LLM_Loss", llm_loss_value, global_step)

                        if config.use_separate_lr and stage == 2:
                            llm_grad_norm = 0.0
                            connector_grad_norm = 0.0
                            llm_param_count = 0
                            connector_param_count = 0

                            for name, param in model_engine.module.named_parameters():
                                if param.grad is not None:
                                    grad_norm = param.grad.norm().item()
                                    if 'llm' in name:
                                        llm_grad_norm += grad_norm ** 2
                                        llm_param_count += 1
                                    elif 'connector' in name:
                                        connector_grad_norm += grad_norm ** 2
                                        connector_param_count += 1

                            if llm_param_count > 0:
                                llm_grad_norm = (llm_grad_norm ** 0.5) / llm_param_count
                                writer.add_scalar("Train/GradNorm_LLM", llm_grad_norm, global_step)

                            if connector_param_count > 0:
                                connector_grad_norm = (connector_grad_norm ** 0.5) / connector_param_count
                                writer.add_scalar("Train/GradNorm_Connector", connector_grad_norm, global_step)

                        if stage in [1, 2] and model_engine.module.stats is not None:
                            stats = model_engine.module.stats

                            if 'loss' in stats:
                                writer.add_scalar("Train/Motion/TotalLoss", stats['loss'], global_step)
                            if 'acc_overall' in stats:
                                writer.add_scalar("Train/Motion/OverallAccuracy", stats['acc_overall'], global_step)
                            if 'tf_ratio' in stats:
                                writer.add_scalar("Train/Motion/TeacherForcingRatio", stats['tf_ratio'], global_step)
                            writer.add_scalar("Train/Motion/TrainingProgress", training_progress, global_step)
                            if 'temporal_kl' in stats:
                                writer.add_scalar("Train/Motion/TemporalKL", stats['temporal_kl'], global_step)

                            if 'expr_loss' in stats:
                                writer.add_scalar("Train/Motion/Expression/Loss", stats['expr_loss'], global_step)
                            if 'expr_acc' in stats:
                                writer.add_scalar("Train/Motion/Expression/Accuracy", stats['expr_acc'], global_step)

                            if 'pose_loss' in stats:
                                writer.add_scalar("Train/Motion/Pose/Loss", stats['pose_loss'], global_step)
                            if 'pose_acc' in stats:
                                writer.add_scalar("Train/Motion/Pose/Accuracy", stats['pose_acc'], global_step)

                            for i in range(4):
                                key = f'expr_acc_scale_{i}'
                                if key in stats:
                                    writer.add_scalar(f"Train/Motion/Expression/Scale{i}_Accuracy", stats[key], global_step)

                            for i in range(4):
                                key = f'pose_acc_scale_{i}'
                                if key in stats:
                                    writer.add_scalar(f"Train/Motion/Pose/Scale{i}_Accuracy", stats[key], global_step)

                            if 'expr_acc' in stats and 'pose_acc' in stats:
                                writer.add_scalars("Train/Motion/Accuracy_Comparison", {
                                    'Expression': stats['expr_acc'],
                                    'Pose': stats['pose_acc']
                                }, global_step)

                            if 'expr_loss' in stats and 'pose_loss' in stats:
                                writer.add_scalars("Train/Motion/Loss_Comparison", {
                                    'Expression': stats['expr_loss'],
                                    'Pose': stats['pose_loss']
                                }, global_step)

                        if global_step % 100 == 0:
                            print_gpu_memory(f"\n[Step {global_step}]", local_rank, is_main_process)

            finally:
                if step % 100 == 0:
                    cleanup_memory()

            if global_step > 0 and global_step % config.save_steps == 0:
                save_path = os.path.join(config.output_dir, f"stage{stage}-epoch{epoch+1}-step{global_step}")

                if is_main_process:
                    print(f"\n{'='*60}")
                    print(f"Saving DeepSpeed checkpoint to: {save_path}")

                client_state = {
                    'global_step': global_step,
                    'epoch': epoch
                }
                model_engine.save_checkpoint(save_path, client_state=client_state)

                if is_main_process:
                    print(f"✓ DeepSpeed checkpoint saved successfully!")
                    print(f"  - Epoch: {epoch+1}")
                    print(f"  - Global step: {global_step}")
                    print(f"  - Learning rate: {optimizer.param_groups[0]['lr']:.2e}")

                    if stage == 1:
                        connector_path = os.path.join(save_path, "connector.pt")
                        torch.save(model_engine.module.connector.state_dict(), connector_path)
                        print(f"  - Connector weights: {connector_path}")
                    elif stage == 2:
                        lora_path = os.path.join(save_path, "lora")
                        model_engine.module.llm.save_pretrained(lora_path)
                        print(f"  - LoRA weights: {lora_path}")

                        connector_path = os.path.join(save_path, "connector.pt")
                        torch.save(model_engine.module.connector.state_dict(), connector_path)
                        print(f"  - Connector weights: {connector_path}")
                    elif stage == 3:
                        lora_path = os.path.join(save_path, "lora")
                        model_engine.module.llm.save_pretrained(lora_path)
                        print(f"  - LoRA weights: {lora_path}")

                    print(f"{'='*60}\n")

                    torch.cuda.empty_cache()

        avg_loss = epoch_loss / max(1, num_batches)

        if is_main_process:
            if writer is not None:
                writer.add_scalar("Epoch/AverageLoss", avg_loss, epoch)
            print(f"\n[Epoch {epoch+1}] Average Loss: {avg_loss:.6f}")

    final_model_dir = config.final_model_name.format(stage=stage)
    final_save_path = os.path.join(config.output_dir, final_model_dir)

    if is_main_process:
        print(f"\n{'='*60}")
        print(f"Saving final DeepSpeed checkpoint to: {final_save_path}")

    client_state = {
        'global_step': global_step,
        'epoch': config.num_epochs
    }
    model_engine.save_checkpoint(final_save_path, client_state=client_state)

    if is_main_process:
        print(f"✓ Final DeepSpeed checkpoint saved!")

        if stage == 1:
            connector_path = os.path.join(final_save_path, "connector.pt")
            torch.save(model_engine.module.connector.state_dict(), connector_path)
            print(f"  - Connector weights: {connector_path}")
        elif stage == 2:
            lora_path = os.path.join(final_save_path, "lora")
            model_engine.module.llm.save_pretrained(lora_path)
            print(f"  - LoRA weights: {lora_path}")

            connector_path = os.path.join(final_save_path, "connector.pt")
            torch.save(model_engine.module.connector.state_dict(), connector_path)
            print(f"  - Connector weights: {connector_path}")
        elif stage == 3:
            lora_path = os.path.join(final_save_path, "lora")
            model_engine.module.llm.save_pretrained(lora_path)
            print(f"  - LoRA weights: {lora_path}")

        print(f"\nStage {stage} training finished!")
        print(f"Final checkpoint saved to: {final_save_path}")
        print(f"{'='*60}")

        if writer is not None:
            writer.close()

    return final_save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepSpeed ZeRO distributed training for LLMAvatar (Stage 1/2/3)")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3],
                        help="Training stage: 1 (Connector only), 2 (LLM + Connector), 3 (LLM only)")
    parser.add_argument("--zero_stage", type=str, default="stage2",
                        choices=["stage2", "stage3", "stage3_no_offload"],
                        help="DeepSpeed ZeRO stage")
    parser.add_argument("--prev_checkpoint", type=str, default=None,
                        help="Path to previous stage checkpoint (for loading pretrained weights)")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to checkpoint to resume training from (includes optimizer state)")
    parser.add_argument("--local_rank", type=int, default=0,
                        help="Local rank for distributed training")

    parser.add_argument("--config", default="config/llm_avatar_rvq_config.yaml")
    args = parser.parse_args()

    # Load all configuration from YAML file (single source of truth)
    config = TrainingConfig.from_yaml(args.config)

    if int(os.environ.get("RANK", 0)) == 0:
        if not os.path.exists(config.output_dir):
            os.makedirs(config.output_dir)

        if args.stage == 2 and not args.prev_checkpoint and not args.resume_from:
            print("Warning: No Stage 1 checkpoint provided. Starting Stage 2 with random Connector initialization.")

    train(config, stage=args.stage, zero_stage=args.zero_stage,
          prev_checkpoint=args.prev_checkpoint, resume_from=args.resume_from)