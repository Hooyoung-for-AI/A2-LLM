import torch
from peft import get_peft_model, LoraConfig as PeftLoraConfig
from modules.A2_LLM import LLMAvatar
from typing import Any, Optional, Dict
import deepspeed
from lora_finetune.training_config import TrainingConfig

def load_model_for_staged_lora_training(
        config: TrainingConfig,
        lora_config: PeftLoraConfig,
        stage: int,
        device: str = 'cpu',
        resume_from: str = None,
        prev_checkpoint: str = None
    ):
    'Args:'

    model_path, vae_path, connector_config, chunk_size, motion_loss_weight = \
        config.model_path, config.vae_path, config.connector_config, config.chunk_size, config.motion_loss_weight

    eot_loss_weight = getattr(config, 'eot_loss_weight', 10.0)

    hidden_layer_index = getattr(config, 'hidden_layer_index', -1)

    print("\n" + "="*80)
    print("🔥 Loading RVQ-based LLMAvatar Model")
    print("="*80)
    print(f"  VQVAE: {vae_path}")
    print(f"  LLM: {model_path}")
    print(f"  Stage: {stage}")
    print(f"  EOT Loss Weight: {eot_loss_weight}x")
    print(f"  Hidden Layer Index: {hidden_layer_index}")
    print("="*80 + "\n")

    model = LLMAvatar(
        model_path=model_path,
        vqvae_path=vae_path,
        connector_config=connector_config,
        chunk_size=chunk_size,
        motion_loss_weight=motion_loss_weight,
        eot_loss_weight=eot_loss_weight,
        hidden_layer_index=hidden_layer_index,
        device=device
    )

    model.stage = stage

    if stage == 1:
        print("\n=== Stage 1: Training MotionConnector only (RVQ) ===")
        freeze_module(model.vqvae)
        freeze_module(model.llm)
        unfreeze_module(model.connector)

        if resume_from:
            import os.path as osp
            connector_path = osp.join(resume_from, "connector.pt")
            if osp.exists(connector_path):
                print(f"Loading RVQ Connector weights from {connector_path}")
                model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                print(f"✓ RVQ Connector weights loaded successfully")

    elif stage == 2:
        print("\n=== Stage 2: Training LLM + MotionConnector (RVQ) ===")
        freeze_module(model.vqvae)
        unfreeze_module(model.connector)

        if resume_from:
            import os.path as osp
            lora_path = osp.join(resume_from, "lora")
            if osp.exists(lora_path):
                print(f"Loading LoRA from checkpoint: {lora_path}")
                from peft import PeftModel
                model.llm = PeftModel.from_pretrained(model.llm, lora_path, is_trainable=True)
                print(f"✓ LoRA weights loaded from checkpoint")
            else:
                print(f"Warning: LoRA path not found at {lora_path}, initializing new LoRA")
                model.llm = get_peft_model(model.llm, lora_config)

            connector_path = osp.join(resume_from, "connector.pt")
            if osp.exists(connector_path):
                print(f"Loading RVQ Connector weights from {connector_path}")
                model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                print(f"✓ RVQ Connector weights loaded from resume_from")
            elif prev_checkpoint:
                connector_path = osp.join(prev_checkpoint, "connector.pt")
                if osp.exists(connector_path):
                    print(f"Loading RVQ Connector weights from prev_checkpoint: {connector_path}")
                    model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                    print(f"✓ RVQ Connector weights loaded from prev_checkpoint")
                else:
                    print(f"Warning: No Connector found in resume_from or prev_checkpoint")
            else:
                print(f"Warning: No Connector checkpoint provided, using random initialization")
        else:
            model.llm = get_peft_model(model.llm, lora_config)

            if prev_checkpoint:
                import os.path as osp
                connector_path = osp.join(prev_checkpoint, "connector.pt")
                if osp.exists(connector_path):
                    print(f"Loading RVQ Connector weights from prev_checkpoint: {connector_path}")
                    model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                    print(f"✓ RVQ Connector weights loaded from prev_checkpoint")


    elif stage == 3:
        print("\n=== Stage 3: Training LLM only (with LoRA, RVQ Connector frozen) ===")
        freeze_module(model.vqvae)
        freeze_module(model.connector)

        if resume_from:
            import os.path as osp
            lora_path = osp.join(resume_from, "lora")
            if osp.exists(lora_path):
                print(f"Loading LoRA from checkpoint: {lora_path}")
                from peft import PeftModel
                model.llm = PeftModel.from_pretrained(model.llm, lora_path, is_trainable=True)
                print(f"✓ LoRA weights loaded from checkpoint")
            else:
                print(f"Warning: LoRA path not found at {lora_path}, initializing new LoRA")
                model.llm = get_peft_model(model.llm, lora_config)
        else:
            model.llm = get_peft_model(model.llm, lora_config)

    print_trainable_parameters(model)

    return model

def load_model_for_full_finetuning(
        config: TrainingConfig,
        stage: int,
        device: str = 'cpu',
        resume_from: str = None,
        prev_checkpoint: str = None
    ):
    'Args:'

    model_path, vae_path, connector_config, chunk_size, motion_loss_weight = \
        config.model_path, config.vae_path, config.connector_config, config.chunk_size, config.motion_loss_weight

    print("\n" + "="*80)
    print("🔥 Loading RVQ-based LLMAvatar Model (Full Finetuning)")
    print("="*80)

    model = LLMAvatar(
        model_path=model_path,
        vqvae_path=vae_path,
        connector_config=connector_config,
        chunk_size=chunk_size,
        motion_loss_weight=motion_loss_weight,
        device=device
    )

    model.stage = stage

    if stage == 1:
        print("\n=== Stage 1: Training MotionConnector only (RVQ) ===")
        freeze_module(model.vqvae)
        freeze_module(model.llm)
        unfreeze_module(model.connector)

        if resume_from:
            import os.path as osp
            connector_path = osp.join(resume_from, "connector.pt")
            if osp.exists(connector_path):
                print(f"Loading RVQ Connector weights from {connector_path}")
                model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                print(f"✓ RVQ Connector weights loaded successfully")

    elif stage == 2:
        print("\n=== Stage 2: Training LLM + MotionConnector (Full Finetuning, RVQ) ===")
        freeze_module(model.vqvae)
        unfreeze_module(model.llm)
        unfreeze_module(model.connector)

        if resume_from:
            import os.path as osp
            llm_path = osp.join(resume_from, "llm_full.pt")
            connector_path = osp.join(resume_from, "connector.pt")

            if osp.exists(llm_path):
                print(f"Loading LLM weights from {llm_path}")
                model.llm.load_state_dict(torch.load(llm_path, map_location='cpu'), strict=False)
                print(f"✓ LLM weights loaded")

            if osp.exists(connector_path):
                print(f"Loading RVQ Connector weights from {connector_path}")
                model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                print(f"✓ RVQ Connector weights loaded")
        elif prev_checkpoint:
            import os.path as osp
            connector_path = osp.join(prev_checkpoint, "connector.pt")
            if osp.exists(connector_path):
                print(f"Loading RVQ Connector from prev_checkpoint: {connector_path}")
                model.connector.load_state_dict(torch.load(connector_path, map_location='cpu'))
                print(f"✓ RVQ Connector loaded")

    elif stage == 3:
        print("\n=== Stage 3: Training LLM only (Full Finetuning, RVQ Connector frozen) ===")
        freeze_module(model.vqvae)
        freeze_module(model.connector)
        unfreeze_module(model.llm)

        if resume_from:
            import os.path as osp
            llm_path = osp.join(resume_from, "llm_full.pt")
            if osp.exists(llm_path):
                print(f"Loading LLM weights from {llm_path}")
                model.llm.load_state_dict(torch.load(llm_path, map_location='cpu'), strict=False)
                print(f"✓ LLM weights loaded")

    print_trainable_parameters(model)

    return model


def freeze_module(module):
    ''
    for param in module.parameters():
        param.requires_grad = False

def unfreeze_module(module):
    ''
    for param in module.parameters():
        param.requires_grad = True

def print_trainable_parameters(model):
    ''
    trainable_params = 0
    all_param = 0
    for name, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"\nTrainable params: {trainable_params:,} || All params: {all_param:,} || Trainable%: {100 * trainable_params / all_param:.2f}%\n")

def get_trainable_parameters(model):
    ''
    return [p for p in model.parameters() if p.requires_grad]

def get_trainable_parameters_grouped(model):
    "Returns:\n        Dict with 'llm' and 'connector' parameter lists"
    llm_params = []
    connector_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'connector' in name:
                connector_params.append(param)
            else:
                llm_params.append(param)

    return {
        'llm': llm_params,
        'connector': connector_params
    }