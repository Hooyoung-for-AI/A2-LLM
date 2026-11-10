import os
import json
import time
import argparse
import wave
import numpy as np
import torch
import yaml
from typing import Dict, List, Optional, Any
from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor, StaticCache
from peft import PeftModel

from utils.utils import (
    get_default_config,
    get_connector_config,
    apply_chat_template,
    padding_mels,
    smooth_flame_params,
    save_silent_video,
    merge_audio_video,
)

from modules.A2_LLM import LLMAvatar
from modules.token2wav import Token2wav
from modules.FLAME.FLAME import FLAME
from modules.renderer.renderer import Renderer


# ===== Performance / stability =====
torch._inductor.config.fx_graph_cache = True
torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
torch._dynamo.config.suppress_errors = True
torch.set_float32_matmul_precision("high")


def _now_ms() -> float:
    return time.time() * 1000.0


class _Pcm16Accumulator:
    def __init__(self, sample_rate: int = 24000, channels: int = 1, sampwidth_bytes: int = 2):
        self.sr = int(sample_rate)
        self.channels = int(channels)
        self.sampwidth = int(sampwidth_bytes)
        self._chunks: List[bytes] = []

    def append(self, pcm_bytes: Optional[bytes]):
        if not pcm_bytes:
            return
        if not isinstance(pcm_bytes, (bytes, bytearray)):
            raise TypeError(f"Expected PCM bytes, got {type(pcm_bytes)}")
        self._chunks.append(bytes(pcm_bytes))

    def write_wav(self, wav_path: str):
        pcm = b"".join(self._chunks) if self._chunks else b""
        if len(pcm) == 0:
            print("[WARN] No PCM accumulated to write wav.")
            return
        os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sampwidth)
            wf.setframerate(self.sr)
            wf.writeframes(pcm)


class OnlineSlidingWindowBlender:
    def __init__(self, window_size: int, stride: int, device: str, motion_dim: int = 58):
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.device = device
        self.motion_dim = int(motion_dim)

        self.blend_w = torch.bartlett_window(self.window_size, periodic=False, device=self.device).view(-1, 1).float()

        self.hidden_buf: List[torch.Tensor] = []    
        self.hidden_t_ms: List[float] = []          

        self.accum: Optional[torch.Tensor] = None   
        self.wsum: Optional[torch.Tensor] = None    
        self._cap = 0

        self.next_window_start = 0
        self.next_emit = 0

        self.emitted_chunks_cpu: List[torch.Tensor] = []  
        self.frame_delay_ms: List[float] = []
        self.total_len: Optional[int] = None

    def _ensure_len(self, T: int):
        if self.accum is None:
            self.accum = torch.zeros((T, self.motion_dim), device=self.device, dtype=torch.float32)
            self.wsum = torch.zeros((T, 1), device=self.device, dtype=torch.float32)
            self._cap = T
            return
        if T <= self._cap:
            return
        
        grow_target = max(T, self._cap * 2)
        grow = grow_target - self._cap
        
        self.accum = torch.cat([self.accum, torch.zeros((grow, self.motion_dim), device=self.device, dtype=torch.float32)], dim=0)
        self.wsum = torch.cat([self.wsum, torch.zeros((grow, 1), device=self.device, dtype=torch.float32)], dim=0)
        self._cap = grow_target

    def add_hidden(self, h: torch.Tensor, t_ms: Optional[float] = None):
        if t_ms is None:
            t_ms = _now_ms()
        if h.dim() == 1:
            h = h.unsqueeze(0)
        self.hidden_buf.append(h)
        self.hidden_t_ms.append(float(t_ms))

    def can_run_one_window(self) -> bool:
        return len(self.hidden_buf) >= (self.next_window_start + self.window_size)

    @torch.no_grad()
    def run_available_windows(self, motion_fn, print_logs: bool = True) -> int:
        ran = 0
        while self.can_run_one_window():
            s = self.next_window_start
            e = s + self.window_size
            self._ensure_len(e + 100) 

            window_hidden = torch.stack(self.hidden_buf[s:e], dim=1)
            reset_flag = (s == 0)

            t0 = _now_ms()
            window_motion = motion_fn(window_hidden, reset_flag)
            
            if not torch.compiler.is_compiling():
                torch.cuda.synchronize()

            m = window_motion[0].to(torch.float32)
            self.accum[s:e] += m * self.blend_w
            self.wsum[s:e] += self.blend_w

            emit_until = s + self.stride
            if self.total_len is not None:
                emit_until = min(emit_until, self.total_len)

            if self.next_emit < emit_until:
                out = self.accum[self.next_emit:emit_until] / (self.wsum[self.next_emit:emit_until] + 1e-8)
                out_cpu = out.detach().cpu()
                self.emitted_chunks_cpu.append(out_cpu)

                t_emit = _now_ms()
                for idx in range(self.next_emit, emit_until):
                    if idx < len(self.hidden_t_ms):
                        self.frame_delay_ms.append(t_emit - self.hidden_t_ms[idx])

                self.next_emit = emit_until

            self.next_window_start += self.stride
            ran += 1

        return ran

    @torch.no_grad()
    def finalize(self, motion_fn, total_len: int, print_logs: bool = True) -> torch.Tensor:
        self.total_len = int(total_len)
        if self.total_len <= 0:
            return torch.zeros((0, self.motion_dim), dtype=torch.float32)

        last_h = self.hidden_buf[-1]
        last_t = self.hidden_t_ms[-1]
        
        max_iter = 100 
        iter_count = 0
        
        while self.next_emit < self.total_len and iter_count < max_iter:
            if not self.can_run_one_window():
                need = (self.next_window_start + self.window_size) - len(self.hidden_buf)
                for _ in range(need):
                    self.hidden_buf.append(last_h)
                    self.hidden_t_ms.append(last_t)
            
            ran = self.run_available_windows(motion_fn, print_logs=False)
            iter_count += 1

        if self.next_emit < self.total_len:
            self._ensure_len(self.total_len)
            out = self.accum[self.next_emit:self.total_len] / (self.wsum[self.next_emit:self.total_len] + 1e-8)
            out_cpu = out.detach().cpu()
            self.emitted_chunks_cpu.append(out_cpu)
            self.next_emit = self.total_len

        if len(self.emitted_chunks_cpu) == 0:
            return torch.zeros((0, self.motion_dim), dtype=torch.float32)

        merged = torch.cat(self.emitted_chunks_cpu, dim=0)
        return merged[:self.total_len]

    def delay_stats(self) -> dict:
        if not self.frame_delay_ms:
            return {}
        arr = np.array(self.frame_delay_ms, dtype=np.float32)
        return {
            "n_frames": int(arr.shape[0]),
            "mean": float(arr.mean()),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
        }


class A2LLMStreamingLevel2Inference:
    def __init__(
        self,
        checkpoint_path: str,
        model_path: str,
        vae_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda",
        max_seq_len: int = 2048,
        fps: int = 25,
        t2w_dynamo_disable: bool = True,
    ):
        self.device = device
        self.max_seq_len = max_seq_len
        self.fps = fps
        self.t2w_dynamo_disable = bool(t2w_dynamo_disable)

        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = get_default_config()

        print("=" * 60)
        print("Initializing A2-LLM Streaming Level2 Inference (Correctness Fix)")
        print(f"  Model path: {model_path}")
        print("=" * 60)

        self.token2wav = Token2wav(os.path.join(model_path, "token2wav"))
        connector_config = get_connector_config(self.config)
        self.avatar_model = LLMAvatar(
            model_path=model_path,
            vqvae_path=vae_path,
            connector_config=connector_config,
            hidden_layer_index=self.config["llm"].get("hidden_layer_index", -3),
            device=device,
        )

        lora_path = os.path.join(checkpoint_path, "lora")
        if os.path.exists(lora_path):
            self.avatar_model.llm = PeftModel.from_pretrained(self.avatar_model.llm, lora_path, is_trainable=False)
            self.avatar_model.llm = self.avatar_model.llm.merge_and_unload()

        connector_path = os.path.join(checkpoint_path, "connector.pt")
        if os.path.exists(connector_path):
            self.avatar_model.connector.load_state_dict(torch.load(connector_path, map_location="cpu"))

        self.avatar_model.eval()

        self.static_cache = StaticCache(
            config=self.avatar_model.llm.config.text_config,
            max_batch_size=1,
            max_cache_len=self.max_seq_len,
            device=device,
            dtype=torch.bfloat16
        )

        def decode_step_func(input_ids, cache_position, past_key_values):
            return self.avatar_model.llm(
                input_ids=input_ids,
                cache_position=cache_position,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
                hidden_layer_indices=self.avatar_model.hidden_layer_index
            )

        print("🚀 Compiling decode step (StaticCache for decode only)...")
        self.compiled_decode_step = torch.compile(decode_step_func, mode="reduce-overhead")

        self.flame = FLAME().to(self.device)
        self.renderer = Renderer().to(self.device)
        self._warmup_done = False

    @torch._dynamo.disable
    def _safe_audio_stream(self, token_queue, prompt_wav, last_chunk):
        with torch.amp.autocast("cuda", enabled=False):
            return self.token2wav.stream(token_queue, prompt_wav=prompt_wav, last_chunk=last_chunk)

    def _warmup(self, prompt_wav: str):
        if self._warmup_done:
            return
        print("[Warmup] Triggering compilation (hybrid DynamicCache→StaticCache)...")

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                # 1. Prefill with DynamicCache
                dummy_text = "Test warmup"
                dummy_ids = self.avatar_model.llm_tokenizer(text=dummy_text, return_tensors="pt")["input_ids"].to(self.device)

                outputs = self.avatar_model.llm(
                    input_ids=dummy_ids,
                    use_cache=True,
                    output_hidden_states=True,
                    hidden_layer_indices=self.avatar_model.hidden_layer_index
                )

                self.static_cache.reset()
                cur_pos = dummy_ids.shape[-1]

                for i in range(5):
                    step_pos = torch.tensor([cur_pos + i], device=self.device)
                    dummy_next = torch.tensor([[1]], dtype=torch.long, device=self.device)
                    _ = self.compiled_decode_step(dummy_next, step_pos, self.static_cache)

                # 3. Motion generation warmup
                dummy_hidden = torch.randn(1, 25, 3584, device=self.device, dtype=torch.bfloat16)
                _ = self.avatar_model.connector.generate_motion(
                    dummy_hidden, None, self.avatar_model._codebook_lookup
                )

                # 4. Token2Wav warmup
                if os.path.exists(prompt_wav):
                    self.token2wav.set_stream_cache(prompt_wav)
                    for _ in range(2):
                        _ = self._safe_audio_stream([200] * 25, prompt_wav=prompt_wav, last_chunk=False)

        self.static_cache.reset()
        self._warmup_done = True
        print("[Warmup] Compilation complete.\n")

    @torch.no_grad()
    def generate(
        self,
        messages: List[Dict[str, Any]],
        output_path: str,
        prompt_wav: str = "assets/default_voice/default_female.wav",
        audio_chunk_size: int = 25,
        motion_window_size: int = 25,
        motion_stride: int = 17,
        apply_smoothing: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        print_chunks: bool = True,
        first_chunk_only: bool = False,
    ) -> Dict:
        
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        self._warmup(prompt_wav)

        lookahead = int(getattr(self.token2wav.flow, "pre_lookahead_len", 0))
        audio_trigger = int(audio_chunk_size + lookahead)

        if print_chunks:
            print(f"[Generate] Temp={temperature}, TopP={top_p}, RepPenalty={repetition_penalty}, Seed={seed}")

        processed_msgs, mels = apply_chat_template(messages)
        prompt_ids = []
        for msg in processed_msgs:
            if isinstance(msg, str):
                prompt_ids.append(self.avatar_model.llm_tokenizer(text=msg, return_tensors="pt")["input_ids"])
            elif isinstance(msg, list):
                prompt_ids.append(torch.tensor([msg], dtype=torch.int32))
        
        input_ids = torch.cat(prompt_ids, dim=-1).to(self.device)
        attention_mask = torch.ones_like(input_ids)

        # Reset Context
        self.avatar_model.reset_motion_context()
        self.token2wav.set_stream_cache(prompt_wav)
        self.static_cache.reset()

        generated_ids = input_ids
        audio_writer = _Pcm16Accumulator(sample_rate=24000)
        token_queue: List[int] = []
        
        blender = OnlineSlidingWindowBlender(
            window_size=motion_window_size, stride=motion_stride, device=self.device
        )

        total_audio_tokens = 0
        audio_chunk_logs = []

        # Performance Metrics
        metrics = {
            "ttft_ms": None,
            "ttfa_ms": None,
            "real_time_factor": None,
        }
        generation_start_time = time.time()
        first_action_chunk_time = None

        # ===== Profiling accumulators =====
        profile = {
            "llm_decode_ms": 0.0,
            "llm_decode_steps": 0,
            "motion_connector_ms": 0.0,
            "motion_connector_calls": 0,
            "audio_rvq_ms": 0.0,
            "audio_rvq_calls": 0,
            "render_ms": 0.0,
            "smoothing_ms": 0.0,
            "first_chunk_llm_ms": 0.0,
            "first_chunk_llm_steps": 0,
            "first_chunk_motion_ms": 0.0,
        }
        first_chunk_done = False

        logits_processor = LogitsProcessorList()
        if repetition_penalty != 1.0:
            logits_processor.append(RepetitionPenaltyLogitsProcessor(penalty=repetition_penalty))

        t0 = _now_ms()

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": True,
            "output_hidden_states": True,
            "hidden_layer_indices": self.avatar_model.hidden_layer_index,
        }

        if len(mels) > 0:
            pm, wl = padding_mels(mels)
            model_inputs.update({
                "wavs": pm.to(self.device).float(),
                "wav_lens": wl.to(self.device)
            })
        else:
            model_inputs.update({"wavs": None, "wav_lens": None})

        outputs = self.avatar_model.llm(**model_inputs)
        dynamic_cache = outputs.past_key_values

        # key shape: [batch, num_heads, seq_len, head_dim]
        actual_cache_len = dynamic_cache[0][0].shape[2]

        num_layers = len(dynamic_cache)
        for layer_idx in range(num_layers):
            key_states = dynamic_cache[layer_idx][0]  # [1, num_heads, seq_len, head_dim]
            value_states = dynamic_cache[layer_idx][1]

            self.static_cache.key_cache[layer_idx][:, :, :actual_cache_len, :] = key_states
            self.static_cache.value_cache[layer_idx][:, :, :actual_cache_len, :] = value_states

        cur_pos = actual_cache_len

        ttft_ms = _now_ms() - t0
        metrics["ttft_ms"] = ttft_ms
        if print_chunks:
            print(f"[TTFT] {ttft_ms:.2f} ms")

        def motion_fn(window_hidden: torch.Tensor, reset_flag: bool) -> torch.Tensor:
            return self.avatar_model._generate_motion_from_hidden_states(window_hidden, reset_context=reset_flag)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(self.max_seq_len - cur_pos):
                last_token_val = generated_ids[0, -1].item()
                current_input_ids = torch.tensor([[last_token_val]], dtype=torch.long, device=self.device)
                step_pos = torch.tensor([cur_pos], device=self.device)

                t_llm0 = _now_ms()
                outputs = self.compiled_decode_step(current_input_ids, step_pos, self.static_cache)
                t_llm1 = _now_ms()
                llm_step_ms = t_llm1 - t_llm0
                profile["llm_decode_ms"] += llm_step_ms
                profile["llm_decode_steps"] += 1
                if not first_chunk_done:
                    profile["first_chunk_llm_ms"] += llm_step_ms
                    profile["first_chunk_llm_steps"] += 1

                next_token_logits = outputs.logits[:, -1, :]

                if repetition_penalty != 1.0:
                    next_token_logits = logits_processor(generated_ids, next_token_logits)

                # Sampling
                if temperature > 0:
                    logits_to_sample = next_token_logits / temperature
                else:
                    logits_to_sample = next_token_logits

                if top_p < 1.0 and temperature > 0:
                    sorted_logits, sorted_indices = torch.sort(logits_to_sample, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits_to_sample[indices_to_remove] = float('-inf')

                probs = torch.softmax(logits_to_sample, dim=-1)

                if temperature > 0:
                    next_token_id = torch.multinomial(probs, num_samples=1)
                else:
                    next_token_id = torch.argmax(logits_to_sample, dim=-1).unsqueeze(-1)

                generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
                token_val = next_token_id.item()
                cur_pos += 1

                if token_val > 151695:
                    audio_token = token_val - 151696
                    token_queue.append(audio_token)

                    h_states = outputs.hidden_states
                    if isinstance(h_states, (tuple, list)):
                        h = h_states[0][:, -1, :].clone()
                    else:
                        h = h_states[:, -1, :].clone()

                    blender.add_hidden(h, t_ms=_now_ms())
                    total_audio_tokens += 1

                    t_mo0 = _now_ms()
                    num_windows_ran = blender.run_available_windows(motion_fn, print_logs=print_chunks)
                    t_mo1 = _now_ms()
                    mo_ms = t_mo1 - t_mo0
                    if num_windows_ran > 0:
                        profile["motion_connector_ms"] += mo_ms
                        profile["motion_connector_calls"] += num_windows_ran
                    if num_windows_ran > 0 and not first_chunk_done:
                        profile["first_chunk_motion_ms"] += mo_ms

                    # Record TTFA only once (first action chunk)
                    if num_windows_ran > 0 and first_action_chunk_time is None:
                        first_action_chunk_time = time.time()
                        metrics["ttfa_ms"] = (first_action_chunk_time - generation_start_time) * 1000
                        first_chunk_done = True
                        if print_chunks:
                            print(f"[TTFA] {metrics['ttfa_ms']:.2f} ms (First action chunk)")

                    if len(token_queue) >= audio_trigger:
                        t_rvq0 = _now_ms()
                        pcm = self._safe_audio_stream(token_queue[:audio_trigger], prompt_wav, last_chunk=False)
                        t_rvq1 = _now_ms()
                        profile["audio_rvq_ms"] += (t_rvq1 - t_rvq0)
                        profile["audio_rvq_calls"] += 1
                        audio_writer.append(pcm)
                        if len(audio_chunk_logs) < 5 and print_chunks:
                             print(f"  [Audio] Chunk processed, queue size: {len(token_queue)}")
                        token_queue = token_queue[audio_chunk_size:]
                        audio_chunk_logs.append({"ts": _now_ms()})
                        if first_chunk_only:
                            break

                elif token_val == self.avatar_model.eos_token_id:
                    print(f"[Stop] EOS token detected")
                    break

        if first_chunk_only:
            flame_params_cpu = blender.finalize(motion_fn, total_len=total_audio_tokens, print_logs=False)

            t_render0 = _now_ms()
            frames = self._render_flame_to_frames(flame_params_cpu)
            t_render1 = _now_ms()
            profile["render_ms"] = t_render1 - t_render0

            audio_path = output_path.replace(".mp4", "_audio.wav")
            audio_writer.write_wav(audio_path)

            temp_video = output_path.replace(".mp4", "_silent.mp4")
            save_silent_video(frames, temp_video, fps=self.fps)
            merge_audio_video(temp_video, audio_path, output_path)
            os.remove(temp_video)

            # Profile breakdown
            print(f"\n{'='*60}")
            print(f"[Latency Breakdown — First Chunk Only]")
            print(f"{'='*60}")
            print(f"  Prefill (TTFT):             {metrics['ttft_ms']:8.2f} ms")
            print(f"  LLM Decode:                 {profile['llm_decode_ms']:8.2f} ms  ({profile['llm_decode_steps']} steps, avg {profile['llm_decode_ms']/max(profile['llm_decode_steps'],1):.2f} ms/step)")
            print(f"    of which first chunk:     {profile['first_chunk_llm_ms']:8.2f} ms  ({profile['first_chunk_llm_steps']} steps)")
            print(f"  Motion Connector:           {profile['motion_connector_ms']:8.2f} ms  ({profile['motion_connector_calls']} calls)")
            print(f"    of which first chunk:     {profile['first_chunk_motion_ms']:8.2f} ms")
            print(f"  Audio RVQ (token2wav):      {profile['audio_rvq_ms']:8.2f} ms  ({profile['audio_rvq_calls']} calls)")
            print(f"  Rendering (FLAME+mesh):     {profile['render_ms']:8.2f} ms  ({len(frames)} frames)")
            print(f"  {'─'*50}")
            total_pipeline = metrics['ttft_ms'] + profile['llm_decode_ms'] + profile['motion_connector_ms'] + profile['audio_rvq_ms'] + profile['render_ms']
            print(f"  TOTAL pipeline:             {total_pipeline:8.2f} ms")
            print(f"  TTFA (wall clock):          {metrics['ttfa_ms']:8.2f} ms")
            print(f"{'='*60}\n")
            return {"output": output_path, "profile": profile, "metrics": metrics}

        if len(token_queue) > 0:
            pcm = self._safe_audio_stream(token_queue, prompt_wav, last_chunk=True)
            audio_writer.append(pcm)

        flame_params_cpu = blender.finalize(motion_fn, total_len=total_audio_tokens, print_logs=print_chunks)

        # Calculate real-time factor
        total_generation_time = time.time() - generation_start_time
        audio_duration = total_audio_tokens / self.fps  # Convert frames to seconds
        if audio_duration > 0:
            metrics["real_time_factor"] = total_generation_time / audio_duration
        else:
            metrics["real_time_factor"] = 0.0

        if apply_smoothing:
            flame_params_cpu = smooth_flame_params(
                flame_params_cpu.to(self.device),
                device=self.device,
                expression_window=None,
                pose_window=7,
                jaw_window=None,
                eyelid_window=3,
            ).detach().float().cpu()

        audio_path = output_path.replace(".mp4", "_audio.wav")
        audio_writer.write_wav(audio_path)

        frames = self._render_flame_to_frames(flame_params_cpu)
        temp_video = output_path.replace(".mp4", "_silent.mp4")
        save_silent_video(frames, temp_video, fps=self.fps)
        merge_audio_video(temp_video, audio_path, output_path)
        os.remove(temp_video)

        delay_stats = blender.delay_stats()

        # Print comprehensive metrics summary
        print(f"\n{'='*60}")
        print(f"[Performance Metrics Summary]")
        print(f"{'='*60}")
        print(f"  TTFT (Time To First Token):        {metrics['ttft_ms']:.2f} ms")
        if metrics['ttfa_ms']:
            print(f"  TTFA (Time To First Action Chunk): {metrics['ttfa_ms']:.2f} ms")
        print(f"  Real-time Factor:                  {metrics['real_time_factor']:.3f}x")
        print(f"  Total Frames:                      {len(frames)}")
        print(f"  Frame Delay (mean):                {delay_stats.get('mean',0):.1f} ms")
        print(f"{'='*60}\n")

        return {"output": output_path, "stats": delay_stats, "metrics": metrics}

    @torch.no_grad()
    def _render_flame_to_frames(self, flame_params_cpu: torch.Tensor) -> np.ndarray:
        flame_params = flame_params_cpu.to(self.device).float()
        T = flame_params.shape[0]
        if T == 0:
            return np.zeros((0, 512, 512, 3), dtype='uint8')

        shape_params = torch.zeros(1, 300, device=self.device, dtype=torch.float32)
        flame_input = {
            "shape_params": shape_params.repeat(T, 1),
            "expression_params": flame_params[:, 0:50],
            "pose_params": flame_params[:, 50:53],
            "jaw_params": flame_params[:, 53:56],
            "eyelid_params": flame_params[:, 56:58],
        }

        cam_params = torch.tensor([6.8575, 0.0211, 0.0089], device=self.device, dtype=torch.float32)
        flame_out = self.flame.forward(flame_input)
        vertices = flame_out["vertices"].contiguous()
        
        if torch.isnan(vertices).any() or torch.isinf(vertices).any():
            vertices = torch.nan_to_num(vertices, nan=0.0, posinf=10.0, neginf=-10.0)

        batch_size = 50
        imgs = []
        for s in range(0, T, batch_size):
            e = min(s + batch_size, T)
            if s > 0: torch.cuda.empty_cache()
            
            r_out = self.renderer.forward(
                vertices=vertices[s:e],
                cam_params=cam_params,
                landmarks_fan=flame_out["landmarks_fan"][s:e],
                landmarks_mp=flame_out["landmarks_mp"][s:e],
            )
            imgs.append(r_out["rendered_img"].detach().cpu())

        images = torch.cat(imgs, dim=0)
        frames = images.numpy().transpose(0, 2, 3, 1)
        frames = (frames * 255).clip(0, 255).astype("uint8")
        return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, default="checkpoints/Step-Audio-2-mini")
    parser.add_argument("--vae_path", type=str, default="checkpoints/rvqvae_final.pth")
    parser.add_argument("--config_path", type=str, default="config/llm_avatar_rvq_config.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_seq_len", type=int, default=1500)
    parser.add_argument("--fps", type=int, default=25)
    
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling probability")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="Repetition penalty")
    parser.add_argument("--first_chunk_only", action="store_true", help="Only generate first chunk + render, for latency profiling")
    
    parser.add_argument("--messages", required=True, help="JSON message list")
    parser.add_argument("--prompt_wav", required=True)
    parser.add_argument("--output_path", default="outputs/streaming.mp4")
    args = parser.parse_args()
    with open(args.messages, encoding="utf-8") as f:
        messages_text = json.load(f)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    model = A2LLMStreamingLevel2Inference(
        checkpoint_path=args.checkpoint_path,
        model_path=args.model_path,
        vae_path=args.vae_path,
        config_path=args.config_path,
        device=args.device,
        max_seq_len=args.max_seq_len,
        fps=args.fps,
        t2w_dynamo_disable=True, 
    )

    model.generate(
        messages_text,
        output_path=args.output_path,
        prompt_wav=args.prompt_wav,
        print_chunks=True,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        first_chunk_only=args.first_chunk_only,
    )

if __name__ == "__main__":
    main()