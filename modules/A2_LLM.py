"""
LLM Avatar - Simplified inference-only version
Clean English version without vLLM and streaming support
"""
import torch
from torch import nn
import torch.nn.functional as F
from transformers import GenerationConfig
from typing import List, Dict, Any, Tuple, Optional

from modules.connector import RVQMotionConnector
from modules.motion_rvqvae import MotionVQVAE
from transformers.generation.logits_process import LogitsProcessorList
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.utils import apply_chat_template, padding_mels


class LLMAvatar(nn.Module):
    """LLM Avatar with RVQ-based motion generation"""

    def __init__(self,
                 model_path: str,
                 vqvae_path: str,
                 connector_config: Dict[str, Any],
                 motion_loss_weight: float = 1.0,
                 chunk_size: int = 25,
                 device: str = 'cuda:0',
                 eot_loss_weight: float = 10.0,
                 hidden_layer_index: int = -1):

        super().__init__()
        self.device = device
        self.chunk_size = chunk_size
        self.eot_loss_weight = eot_loss_weight
        self.hidden_layer_index = hidden_layer_index

        self.llm_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="right")
        # self.llm = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(self.device)
        print(model_path)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=self.device
        )

        self.llm_tokenizer.eos_token = "<|EOT|>"
        self.llm.config.eos_token_id = self.llm_tokenizer.convert_tokens_to_ids("<|EOT|>")
        self.eos_token_id = self.llm_tokenizer.convert_tokens_to_ids("<|EOT|>")

        # Load RVQ Connector
        self.connector = RVQMotionConnector(**connector_config)
        self.connector.to(self.device, torch.bfloat16)

        # Load RVQ-based VQVAE
        checkpoint = torch.load(vqvae_path, map_location='cpu')
        vqvae_args = checkpoint.get('args', {})

        self.vqvae = MotionVQVAE(
            vocab_size=vqvae_args.get('vocab_size', 256),
            num_quantizers=vqvae_args.get('num_quantizers', 8),
            z_channels=vqvae_args.get('z_channels', 128),
            ch=vqvae_args.get('ch', 256),
            num_res_blocks=vqvae_args.get('num_res_blocks', 2),
            dropout=vqvae_args.get('dropout', 0.1),
            beta=vqvae_args.get('beta', 0.25),
            temporal_group_size=vqvae_args.get('temporal_group_size', 5),
            test_mode=True
        )

        self.vqvae.load_state_dict(checkpoint['model_state_dict'])
        self.vqvae.to(self.device).eval()
        for param in self.vqvae.parameters():
            param.requires_grad = False

        # Set attributes
        self.vocab_size = vqvae_args.get('vocab_size', 256)
        self.num_quantizers = vqvae_args.get('num_quantizers', 8)
        self.temporal_group_size = vqvae_args.get('temporal_group_size', 5)
        self.motion_dim = 58

        # Initialize context
        self.previous_indices = None
        self.motion_loss_weight = motion_loss_weight
        self.stage = 0
        self.stats = None

    def _codebook_lookup(self, indices: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Lookup codebook vectors from indices"""
        with torch.no_grad():
            if indices.dtype != torch.long:
                indices = indices.long()
            vectors = self.vqvae.quantize.layers[layer_idx].embedding(indices)
            return vectors.to(dtype=torch.bfloat16)

    def enable_input_require_grads(self):
        """Enable input gradient computation for gradient checkpointing and LoRA training"""
        def make_inputs_require_grads(_module, _input, output):
            output.requires_grad_(True)

        if hasattr(self.llm, 'enable_input_require_grads'):
            self.llm.enable_input_require_grads()
        else:
            self.llm.get_input_embeddings().register_forward_hook(make_inputs_require_grads)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        wavs: torch.Tensor = None,
        wav_lens: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        flames: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        is_dummy_flame: bool = False,
        training_progress: float = 0.0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Forward pass for training"""
        need_hidden_states = True

        llm_outputs = self.llm(
            input_ids=input_ids,
            wavs=wavs,
            wav_lens=wav_lens,
            attention_mask=attention_mask,
            labels=None,
            output_hidden_states=need_hidden_states,
            hidden_layer_indices=self.hidden_layer_index,
            **kwargs
        )

        # Compute weighted LLM loss
        loss_lm = None
        if labels is not None:
            logits = llm_outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_weights = torch.ones_like(shift_labels, dtype=shift_logits.dtype)
            eot_mask = (shift_labels == self.eos_token_id)
            loss_weights[eot_mask] = self.eot_loss_weight

            loss_fct = nn.CrossEntropyLoss(reduction='none')
            shift_logits_flat = shift_logits.view(-1, shift_logits.size(-1))
            shift_labels_flat = shift_labels.view(-1)
            loss_weights_flat = loss_weights.view(-1)

            per_token_loss = loss_fct(shift_logits_flat, shift_labels_flat)
            weighted_loss = per_token_loss * loss_weights_flat

            valid_mask = (shift_labels_flat != -100)
            if valid_mask.sum() > 0:
                loss_lm = weighted_loss[valid_mask].sum() / valid_mask.sum()
            else:
                loss_lm = weighted_loss.sum() * 0.0

        loss_motion = None

        if flames is not None:
            if llm_outputs.hidden_states is None or len(llm_outputs.hidden_states) == 0:
                raise RuntimeError("No hidden states available")

            selected_layers = llm_outputs.hidden_states[0]

            B, _, D_hidden = selected_layers.shape
            expanded_mask = audio_mask.unsqueeze(-1).expand_as(selected_layers)
            audio_only_hidden_states = selected_layers[expanded_mask].view(B, -1, D_hidden)

            B, T_audio, D_hidden = audio_only_hidden_states.shape
            T_target = flames.shape[1]
            if T_audio < T_target:
                audio_only_hidden_states = torch.nn.functional.pad(
                    audio_only_hidden_states,
                    (0, 0, 0, T_target - T_audio),
                    mode='constant',
                    value=0
                )
            elif T_audio > T_target:
                audio_only_hidden_states = audio_only_hidden_states[:, :T_target, :]

            audio_only_hidden_states = audio_only_hidden_states.reshape(-1, self.chunk_size, D_hidden)
            flame_reshaped = flames.reshape(-1, self.chunk_size, flames.shape[-1])

            self.vqvae.eval()

            with torch.no_grad():
                target_indices = self.vqvae.encode_to_indices(flame_reshaped)

            loss_motion, stats = self.connector(
                llm_hidden_states=audio_only_hidden_states,
                prev_indices=None,
                target_indices=target_indices,
                codebook_lookup=self._codebook_lookup,
                training_progress=training_progress,
            )

            if is_dummy_flame:
                loss_motion = loss_motion * 0.0
                stats = {k: v * 0.0 if isinstance(v, torch.Tensor) else 0.0 for k, v in stats.items()}

            self.stats = stats

        total_loss = None
        if self.stage == 1:
            total_loss = self.motion_loss_weight * loss_motion if loss_motion is not None else None
        elif self.stage == 2:
            if loss_motion is not None and loss_lm is not None:
                total_loss = loss_lm + self.motion_loss_weight * loss_motion
            elif loss_lm is not None:
                total_loss = loss_lm
            elif loss_motion is not None:
                total_loss = self.motion_loss_weight * loss_motion
        elif self.stage == 3:
            total_loss = loss_lm

        return CausalLMOutputWithPast(
            loss=total_loss,
            logits=llm_outputs.logits,
            past_key_values=llm_outputs.past_key_values,
            hidden_states=llm_outputs.hidden_states,
            attentions=llm_outputs.attentions,
        )

    @torch.no_grad()
    def _generate_dialogue_and_hidden_states(
        self,
        generate_inputs: Dict[str, torch.Tensor],
        generation_config: GenerationConfig
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate dialogue tokens and extract hidden states"""
        model_kwargs = generate_inputs.copy()
        input_ids = model_kwargs.pop("input_ids")
        max_new_tokens = generation_config.max_new_tokens

        # Ensure input_ids is long type for all operations
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()

        generated_ids_context = input_ids.clone()
        all_hidden_states = []
        past_key_values = None

        self.llm._prepare_special_tokens(generation_config, device=input_ids.device)

        logits_processor = self.llm._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids.shape[-1],
            encoder_input_ids=input_ids,
            prefix_allowed_tokens_fn=None,
            logits_processor=LogitsProcessorList(),
        )

        for i in range(max_new_tokens):
            if i == 0:
                model_inputs = self.llm.prepare_inputs_for_generation(input_ids, **model_kwargs)
            else:
                model_inputs = self.llm.prepare_inputs_for_generation(
                    generated_ids_context[:, -1:], past_key_values=past_key_values
                )

            outputs = self.llm(
                **model_inputs,
                use_cache=True,
                output_hidden_states=True,
                hidden_layer_indices=self.hidden_layer_index,
            )

            next_token_logits = outputs.logits[:, -1, :]
            last_hidden_state = outputs.hidden_states[0][:, -1, :]

            processed_logits = logits_processor(generated_ids_context, next_token_logits)

            if generation_config.do_sample:
                probs = F.softmax(processed_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
            else:
                next_token_id = torch.argmax(processed_logits, dim=-1).unsqueeze(-1)

            # Ensure next_token_id is long type
            if next_token_id.dtype != torch.long:
                next_token_id = next_token_id.long()

            generated_ids_context = torch.cat([generated_ids_context, next_token_id], dim=-1)
            all_hidden_states.append(last_hidden_state)

            if next_token_id.item() == self.eos_token_id:
                break

            past_key_values = outputs.past_key_values

        if not all_hidden_states:
            return torch.tensor([], dtype=torch.long), torch.tensor([])

        final_ids = generated_ids_context[0, input_ids.shape[-1]:]
        final_hidden_states = torch.cat(all_hidden_states, dim=0).unsqueeze(0)

        return final_ids, final_hidden_states

    @torch.no_grad()
    def _generate_motion_from_hidden_states(
        self,
        llm_hidden_states_chunk: torch.Tensor,
        reset_context: bool = False
    ):
        """Generate motion parameters from LLM hidden states"""
        if reset_context or self.previous_indices is None:
            self.reset_motion_context()

        indices = self.connector.generate_motion(
            llm_hidden_states_chunk=llm_hidden_states_chunk,
            prev_indices=self.previous_indices,
            codebook_lookup=self._codebook_lookup,
        )

        self.previous_indices = indices
        pred_motion = self.vqvae.decode_from_indices(indices)

        return pred_motion

    def generate_with_avatar(
        self,
        messages: List[Dict[str, Any]],
        **kwargs
    ) -> Dict[str, Any]:
        """Generate avatar with basic chunking"""
        self.reset_motion_context()

        messages, mels = apply_chat_template(messages)
        prompt_ids = []
        for msg in messages:
            if isinstance(msg, str):
                prompt_ids.append(self.llm_tokenizer(text=msg, return_tensors="pt", padding=True)["input_ids"])
            elif isinstance(msg, list):
                prompt_ids.append(torch.tensor([msg], dtype=torch.int32))
            else:
                raise ValueError(f"Unsupported content type: {type(msg)}")
        prompt_ids = torch.cat(prompt_ids, dim=-1).to(self.llm.device)
        attention_mask = torch.ones_like(prompt_ids)

        if len(mels)==0:
            mels = None
            mel_lengths = None
        else:
            mels, mel_lengths = padding_mels(mels)
            mels = mels.to(self.device)
            mel_lengths = mel_lengths.to(self.device)

        generate_inputs = {
            "input_ids": prompt_ids,
            "wavs": mels,
            "wav_lens": mel_lengths,
            "attention_mask":attention_mask
        }

        generation_config_dict = dict(
            max_new_tokens=2048,
            pad_token_id=self.llm_tokenizer.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        generation_config_dict.update(kwargs)
        generation_config = GenerationConfig(**generation_config_dict)

        output_token_ids, llm_hidden_states = self._generate_dialogue_and_hidden_states(
            generate_inputs, generation_config
        )

        output_text_tokens = [i.item() for i in output_token_ids if i.item() < 151688]
        output_text = self.llm_tokenizer.decode(output_text_tokens, skip_special_tokens=True)

        mask = output_token_ids > 151695
        output_audio_tokens = (output_token_ids[mask] - 151696).tolist()
        audio_hidden_state = llm_hidden_states[:, mask, :]

        all_flame_params = []
        total_hidden_states_len = audio_hidden_state.shape[1]

        remainder = total_hidden_states_len % self.chunk_size
        if remainder > 0:
            pad_num = self.chunk_size - remainder
            audio_hidden_state = torch.nn.functional.pad(
                audio_hidden_state,
                (0, 0, 0, pad_num),
                mode='replicate'
            )
        B, _, D = audio_hidden_state.shape
        audio_hidden_state = audio_hidden_state.reshape(B, -1, self.chunk_size, D)

        for i in range(0, audio_hidden_state.shape[1]):
            current_chunk = audio_hidden_state[:, i, :, :]
            reset_flag = (i == 0)
            flame_params_chunk = self._generate_motion_from_hidden_states(current_chunk, reset_context=reset_flag)
            all_flame_params.append(flame_params_chunk)

        all_flame_params = torch.cat(all_flame_params, dim=1)
        all_flame_params = all_flame_params[:,:total_hidden_states_len]

        return {
            "text": output_text,
            "audio_tokens": output_audio_tokens,
            "flame_params": all_flame_params
        }

    @torch.no_grad()
    def generate_with_avatar_sliding_window(
        self,
        messages: List[Dict[str, Any]],
        window_size: int = 25,
        stride: int = 10,
        pose_limit: float = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate avatar with sliding window blending"""
        self.reset_motion_context()

        messages, mels = apply_chat_template(messages)
        prompt_ids = []
        for msg in messages:
            if isinstance(msg, str):
                prompt_ids.append(self.llm_tokenizer(text=msg, return_tensors="pt", padding=True)["input_ids"])
            elif isinstance(msg, list):
                prompt_ids.append(torch.tensor([msg], dtype=torch.int32))
            else:
                raise ValueError(f"Unsupported content type: {type(msg)}")
        prompt_ids = torch.cat(prompt_ids, dim=-1).to(self.llm.device)
        attention_mask = torch.ones_like(prompt_ids)

        if len(mels) == 0:
            mels = None
            mel_lengths = None
        else:
            mels, mel_lengths = padding_mels(mels)
            mels = mels.to(self.device)
            mel_lengths = mel_lengths.to(self.device)

        generate_inputs = {
            "input_ids": prompt_ids,
            "wavs": mels,
            "wav_lens": mel_lengths,
            "attention_mask": attention_mask
        }

        generation_config_dict = dict(
            max_new_tokens=2048,
            pad_token_id=self.llm_tokenizer.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        generation_config_dict.update(kwargs)
        generation_config = GenerationConfig(**generation_config_dict)

        output_token_ids, llm_hidden_states = self._generate_dialogue_and_hidden_states(
            generate_inputs, generation_config
        )

        output_text_tokens = [i.item() for i in output_token_ids if i.item() < 151688]
        output_text = self.llm_tokenizer.decode(output_text_tokens, skip_special_tokens=True)

        mask = output_token_ids > 151695
        output_audio_tokens = (output_token_ids[mask] - 151696).tolist()
        audio_hidden_state = llm_hidden_states[:, mask, :]

        total_hidden_states_len = audio_hidden_state.shape[1]

        padded_len = total_hidden_states_len
        pad_amount = (stride - (total_hidden_states_len - window_size) % stride) % stride
        if pad_amount > 0:
            last_frame = audio_hidden_state[:, -1:, :]
            padding = last_frame.repeat(1, pad_amount, 1)
            audio_hidden_state_padded = torch.cat([audio_hidden_state, padding], dim=1)
            padded_len = total_hidden_states_len + pad_amount
        else:
            audio_hidden_state_padded = audio_hidden_state

        B, _, D = audio_hidden_state.shape
        audio_hidden_state_padded = audio_hidden_state_padded.to(self.device)

        output_sequence = torch.zeros((1, padded_len, 58), device=self.device, dtype=torch.float32)
        window_sum = torch.zeros((padded_len, 1), device=self.device, dtype=torch.float32)

        blending_window = torch.bartlett_window(
            window_size, periodic=False, device=self.device
        ).view(-1, 1).to(torch.float32)

        num_windows = (padded_len - window_size) // stride + 1

        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False

        iterator = range(num_windows)
        if use_tqdm:
            iterator = tqdm(iterator, desc="Generating motion")

        self.reset_motion_context()

        for i in iterator:
            start_frame = i * stride
            end_frame = start_frame + window_size

            window_hidden = audio_hidden_state_padded[:, start_frame:end_frame, :]
            reset_flag = (i == 0)
            window_motion = self._generate_motion_from_hidden_states(window_hidden, reset_context=reset_flag)

            actual_end = min(end_frame, total_hidden_states_len)
            actual_window_size = actual_end - start_frame

            if actual_window_size > 0:
                if actual_window_size < window_size:
                    current_blend_window = blending_window[:actual_window_size]
                    current_motion = window_motion[0, :actual_window_size, :]
                else:
                    current_blend_window = blending_window
                    current_motion = window_motion[0, :, :]

                output_sequence[0, start_frame:actual_end, :] += current_motion * current_blend_window
                window_sum[start_frame:actual_end, :] += current_blend_window

        output_sequence = output_sequence / (window_sum + 1e-8)
        all_flame_params = output_sequence[:, :total_hidden_states_len, :]

        return {
            "text": output_text,
            "audio_tokens": output_audio_tokens,
            "flame_params": all_flame_params
        }

    def reset_motion_context(self):
        """Reset motion generation context"""
        self.previous_indices = None
