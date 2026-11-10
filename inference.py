import os
import torch
from typing import Dict, List, Optional
import yaml
from peft import PeftModel
from utils.utils import (
    get_default_config,
    get_connector_config,
    smooth_flame_params,
    save_silent_video,
    merge_audio_video
)


class A2LLMInference:
    """
    A2-LLM Inference Pipeline

    Generates synchronized avatar animations from audio/text input
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_path: str,
        vae_path: str,
        config_path: Optional[str] = None,
        device: str = 'cuda'
    ):
        self.device = device
        self.checkpoint_path = checkpoint_path

        # Load configuration
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        elif config_path:
            print(f"Warning: config file not found at {config_path}, using built-in defaults")
            self.config = get_default_config()
        else:
            self.config = get_default_config()

        print("=" * 60)
        print("Initializing A2-LLM Inference Pipeline")
        print(f"  Model path: {model_path}")
        print(f"  VAE path: {vae_path}")
        print(f"  Checkpoint path: {checkpoint_path}")
        print(f"  Device: {device}")
        print("=" * 60)

        # Import required modules
        from modules.A2_LLM import LLMAvatar
        from modules.token2wav import Token2wav
        from modules.FLAME.FLAME import FLAME
        from modules.renderer.renderer import Renderer

        # Initialize Token2Wav
        token2wav_path = os.path.join(model_path, 'token2wav')
        self.token2wav = Token2wav(token2wav_path)

        # Build connector config, then auto-align with checkpoint weights if available.
        connector_path = os.path.join(checkpoint_path, "connector.pt")
        connector_config = get_connector_config(self.config)
        if os.path.exists(connector_path):
            connector_overrides = self._infer_connector_overrides(connector_path)
            if connector_overrides:
                print("Auto-aligned connector config from checkpoint:")
                for key, new_value in connector_overrides.items():
                    old_value = connector_config.get(key)
                    if old_value != new_value:
                        print(f"  - {key}: {old_value} -> {new_value}")
                connector_config.update(connector_overrides)
        else:
            print(f"Warning: Connector weights not found at {connector_path}")

        # Initialize LLMAvatar model
        self.avatar_model = LLMAvatar(
            model_path=model_path,
            vqvae_path=vae_path,
            connector_config=connector_config,
            hidden_layer_index=self.config['llm'].get('hidden_layer_index', -3),
            device=device
        )

        # Load LoRA weights
        lora_path = os.path.join(checkpoint_path, "lora")
        if os.path.exists(lora_path):
            print(f"Loading LoRA weights from: {lora_path}")
            self.avatar_model.llm = PeftModel.from_pretrained(
                self.avatar_model.llm,
                lora_path,
                is_trainable=False
            )
            print("✓ LoRA weights loaded")
        else:
            print(f"Warning: LoRA weights not found at {lora_path}")

        # Load Connector weights
        if os.path.exists(connector_path):
            print(f"Loading Connector weights from: {connector_path}")
            self.avatar_model.connector.load_state_dict(
                torch.load(connector_path, map_location='cpu')
            )
            print("✓ Connector weights loaded")
        else:
            print(f"Warning: Connector weights not found at {connector_path}")

        # Set to evaluation mode
        self.avatar_model.eval()

        # Initialize FLAME and Renderer
        self.flame = FLAME().to(device)
        self.renderer = Renderer().to(device)

        print("✓ A2-LLM initialized successfully!")
        print("=" * 60)

    @staticmethod
    def _infer_connector_overrides(connector_path: str) -> Dict:
        """Infer connector architecture from saved connector state dict."""
        state = torch.load(connector_path, map_location='cpu')
        overrides = {}

        llm_proj = state.get("llm_proj.weight")
        if isinstance(llm_proj, torch.Tensor) and llm_proj.ndim == 2:
            overrides["hidden_size"] = int(llm_proj.shape[0])
            overrides["llm_dim"] = int(llm_proj.shape[1])

        motion_proj = state.get("motion_projs.0.weight")
        if isinstance(motion_proj, torch.Tensor) and motion_proj.ndim == 2:
            overrides["hidden_size"] = int(motion_proj.shape[0])
            overrides["vae_channels"] = int(motion_proj.shape[1])

        pred_head = state.get("prediction_heads.0.1.weight")
        if isinstance(pred_head, torch.Tensor) and pred_head.ndim == 2:
            overrides["vocab_size"] = int(pred_head.shape[0])
            overrides["hidden_size"] = int(pred_head.shape[1])

        quantizer_ids = set()
        for key in state.keys():
            if key.startswith("motion_projs.") and key.endswith(".weight"):
                parts = key.split(".")
                if len(parts) > 2 and parts[1].isdigit():
                    quantizer_ids.add(int(parts[1]))
        if quantizer_ids:
            overrides["num_quantizers"] = max(quantizer_ids) + 1

        layer_ids = set()
        for key in state.keys():
            if key.startswith("transformer_blocks."):
                parts = key.split(".")
                if len(parts) > 2 and parts[1].isdigit():
                    layer_ids.add(int(parts[1]))
        if layer_ids:
            overrides["connector_depth"] = max(layer_ids) + 1

        has_self_attn = any(".self_attn." in key for key in state.keys())
        has_cross_attn = any(".cross_attn." in key for key in state.keys())
        if has_self_attn:
            overrides["use_self_attn"] = True
        elif has_cross_attn:
            overrides["use_self_attn"] = False

        return overrides

    def generate(
        self,
        messages: List[Dict],
        output_path: str = "output.mp4",
        apply_smoothing: bool = True,
        prompt_wav: str = "assets/default_voice/default_female.wav",
        **generation_kwargs
    ) -> Dict:
        # Generate avatar video from input messages

        # Merge generation parameters
        gen_params = self.config['generation_params'].copy()
        gen_params.update(generation_kwargs)

        print(f"\nGenerating avatar from messages...")
        print(f"  Messages: {messages}")
        print(f"  Generation params: {gen_params}")

        # Generate with sliding window
        results = self.avatar_model.generate_with_avatar_sliding_window(
            messages,
            window_size=25,
            stride=3,
            **gen_params
        )

        # Process audio tokens
        audio_tokens = results['audio_tokens']
        audio = [x for x in audio_tokens if x < 6561]  # Remove padding
        audio_data = self.token2wav(
            audio,
            prompt_wav=prompt_wav
        )

        # Save audio
        audio_path = output_path.replace('.mp4', '_audio.wav')
        with open(audio_path, 'wb') as f:
            f.write(audio_data)

        # Get FLAME parameters
        flame_params = results['flame_params'][0]

        # Apply smoothing if requested
        if apply_smoothing:
            print(f"\nApplying temporal smoothing...")
            flame_params = smooth_flame_params(
                flame_params,
                device=self.device,
                expression_window=None,
                pose_window=5,
                jaw_window=None,
                eyelid_window=3
            )

        # Prepare FLAME input
        shape_params = torch.zeros(1, 300).float().to(self.device)
        flame_input_dict = {
            'shape_params': shape_params.repeat(flame_params.shape[0], 1),
            'expression_params': flame_params[:, 0:50],
            'pose_params': flame_params[:, 50:53],
            'jaw_params': flame_params[:, 53:56],
            'eyelid_params': flame_params[:, 56:58]
        }

        # Generate FLAME vertices
        cam_params = torch.Tensor([6.8575, 0.0211, 0.0089]).to(self.device)
        flame_output = self.flame.forward(flame_input_dict)
        vertices = flame_output['vertices'].contiguous()

        # Clean up any NaN or Inf values
        if torch.isnan(vertices).any() or torch.isinf(vertices).any():
            print("Warning: NaN or Inf detected in vertices, cleaning...")
            vertices = torch.nan_to_num(vertices, nan=0.0, posinf=10.0, neginf=-10.0)

        # Render video in batches
        print(f"\nRendering video...")
        num_frames = vertices.shape[0]
        batch_size = 50
        all_images = []

        for batch_start in range(0, num_frames, batch_size):
            batch_end = min(batch_start + batch_size, num_frames)

            if batch_start > 0:
                torch.cuda.empty_cache()

            batch_vertices = vertices[batch_start:batch_end]
            batch_landmarks_fan = flame_output['landmarks_fan'][batch_start:batch_end]
            batch_landmarks_mp = flame_output['landmarks_mp'][batch_start:batch_end]

            renderer_output = self.renderer.forward(
                vertices=batch_vertices,
                cam_params=cam_params,
                landmarks_fan=batch_landmarks_fan,
                landmarks_mp=batch_landmarks_mp
            )
            batch_images = renderer_output['rendered_img']
            all_images.append(batch_images.detach().cpu())

        images = torch.cat(all_images, dim=0)

        # Convert to numpy and save
        frames = images.numpy()
        frames = frames.transpose(0, 2, 3, 1)
        frames = (frames * 255).astype('uint8')

        # Save video
        temp_video_path = "temp_video.mp4"
        save_silent_video(frames, temp_video_path, fps=25)
        merge_audio_video(temp_video_path, audio_path, output_path)
        os.remove(temp_video_path)

        print(f"✓ Avatar generated successfully!")
        print(f"  Output video: {output_path}")
        print(f"  Output audio: {audio_path}")

        return {
            'video_path': output_path,
            'audio_path': audio_path,
            'num_frames': num_frames,
            'flame_params': flame_params
        }


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Generate speech and avatar motion")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--model_path", default="checkpoints/Step-Audio-2-mini")
    parser.add_argument("--vae_path", default="checkpoints/rvqvae_final.pth")
    parser.add_argument("--config_path", default="config/llm_avatar_rvq_config.yaml")
    parser.add_argument("--messages", required=True, help="JSON file containing a message list")
    parser.add_argument("--prompt_wav", required=True, help="User-provided reference voice")
    parser.add_argument("--output_path", default="outputs/avatar.mp4")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with open(args.messages, encoding="utf-8") as f:
        messages = json.load(f)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    model = A2LLMInference(checkpoint_path=args.checkpoint_path, model_path=args.model_path,
                          vae_path=args.vae_path, config_path=args.config_path, device=args.device)
    model.generate(messages, output_path=args.output_path, prompt_wav=args.prompt_wav)


if __name__ == "__main__":
    main()
