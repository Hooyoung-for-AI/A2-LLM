from dataclasses import dataclass, field
from typing import List, Optional
import torch
import yaml

@dataclass
class LoraConfig:
    """LoRA configuration loaded from YAML"""
    r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: List[str]

    @classmethod
    def from_yaml(cls, yaml_config: dict):
        """Create LoraConfig from YAML config"""
        return cls(
            r=yaml_config['lora']['r'],
            lora_alpha=yaml_config['lora']['lora_alpha'],
            lora_dropout=yaml_config['lora']['lora_dropout'],
            target_modules=yaml_config['lora']['target_modules']
        )

@dataclass
class TrainingConfig:
    """Training configuration - all parameters loaded from YAML"""

    # Paths (no defaults - required fields)
    model_path: str
    vae_path: str
    audio_tokenizer_path: str
    dataset_path: str
    output_dir: str
    final_model_name: str

    # Training schedule (no defaults - required fields)
    batch_size: int
    gradient_accumulation_steps: int
    num_epochs: int

    # Learning rates (no defaults - required fields)
    learning_rate: float
    connector_learning_rate: float
    use_separate_lr: bool

    # Optimization (no defaults - required fields)
    weight_decay: float
    warmup_steps: int

    # Loss weights (no defaults - required fields)
    motion_loss_weight: float
    initial_motion_loss_weight: float
    final_motion_loss_weight: float
    motion_loss_rampup_epochs: int
    eot_loss_weight: float

    # Checkpointing (no defaults - required fields)
    save_steps: int
    save_epochs: int
    save_optimizer_states: bool
    keep_last_n_checkpoints: int

    # Distributed training (no defaults - required fields)
    backend: str
    init_method: str

    # Logging (no defaults - required fields)
    seed: int
    logging_steps: int

    # LoRA configuration (no defaults - required fields)
    lora: LoraConfig

    # Fields with defaults (must come after fields without defaults)
    config_path: str = 'config/llm_avatar_rvq_config.yaml'
    max_samples: Optional[int] = None
    world_size: int = field(default_factory=lambda: torch.cuda.device_count())
    connector_config: dict = field(default_factory=dict)
    generation_params: dict = field(default_factory=dict)
    chunk_size: int = 25
    hidden_layer_index: int = -1

    @classmethod
    def from_yaml(cls, yaml_path: str = 'config/llm_avatar_rvq_config.yaml'):
        """
        Load all training configuration from YAML file.
        This ensures single source of truth for all parameters.
        """
        with open(yaml_path, 'r') as file:
            config = yaml.safe_load(file)

        # Load LoRA config
        lora_config = LoraConfig.from_yaml(config)

        # Build connector config
        connector_config = {
            # LLM interface parameters
            'llm_dim': config['llm']['llm_hidden_dim'],
            'hidden_size': config['connector']['hidden_size'],

            # Unified RVQ configuration
            'vocab_size': config['connector']['vocab_size'],
            'num_quantizers': config['connector']['num_quantizers'],
            'vae_channels': config['connector']['vae_channels'],
            'loss_weight': config['connector'].get('loss_weight', 1.0),
            'connector_depth': config['connector']['num_layers'],
            'num_heads': config['connector']['num_heads'],
            'use_self_attn': config['connector'].get('use_self_attn', False),
            'dropout': config['connector']['dropout'],

            # Temporal dimensions
            'chunk_frames': config['connector']['chunk_frames'],
            'latent_frames': config['connector']['latent_frames'],
        }

        # Build generation params
        generation_params = {
            "max_new_tokens": config['generation_params']['max_new_tokens'],
            "temperature": config['generation_params']['temperature'],
            "repetition_penalty": config['generation_params']['repetition_penalty'],
            "top_p": config['generation_params']['top_p'],
            "do_sample": config['generation_params']['do_sample']
        }

        # Create training config from YAML
        training_config = cls(
            # Paths
            model_path=config['llm']['model_path'],
            vae_path=config['vae']['checkpoint_path'],
            audio_tokenizer_path=config['training']['audio_tokenizer_path'],
            dataset_path=config['training']['dataset_path'],
            output_dir=config['training']['output_dir'],
            final_model_name=config['training']['final_model_name'],
            config_path=yaml_path,

            # Training schedule
            batch_size=config['training']['batch_size'],
            gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
            num_epochs=config['training']['num_epochs'],
            max_samples=config['training']['max_samples'],

            # Learning rates
            learning_rate=config['training']['learning_rate'],
            connector_learning_rate=config['training']['connector_learning_rate'],
            use_separate_lr=config['training']['use_separate_lr'],

            # Optimization
            weight_decay=config['training']['weight_decay'],
            warmup_steps=config['training']['warmup_steps'],

            # Loss weights
            motion_loss_weight=config['training']['motion_loss_weight'],
            initial_motion_loss_weight=config['training']['initial_motion_loss_weight'],
            final_motion_loss_weight=config['training']['final_motion_loss_weight'],
            motion_loss_rampup_epochs=config['training']['motion_loss_rampup_epochs'],
            eot_loss_weight=config['training']['eot_loss_weight'],

            # Checkpointing
            save_steps=config['training']['save_steps'],
            save_epochs=config['training']['save_epochs'],
            save_optimizer_states=config['training']['save_optimizer_states'],
            keep_last_n_checkpoints=config['training']['keep_last_n_checkpoints'],

            # Distributed training
            backend=config['training']['backend'],
            init_method=config['training']['init_method'],

            # Logging
            seed=config['training']['seed'],
            logging_steps=config['training']['logging_steps'],

            # LoRA
            lora=lora_config,

            # Connector config
            connector_config=connector_config,

            # Generation params
            generation_params=generation_params,

            # Chunk size
            chunk_size=config['llm']['patch_len'],

            # 🔥 Hidden layer index
            hidden_layer_index=config['llm'].get('hidden_layer_index', -1),
        )

        return training_config
