import librosa
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import torchaudio
from typing import List
import os
import cv2
import subprocess

def apply_chat_template(messages: list):
        results = []
        mels = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                role = "human"
            if isinstance(content, str):
                text_with_audio = f"<|BOT|>{role}\n{content}"
                text_with_audio += '<|EOT|>' if msg.get('eot', True) else ''
                results.append(text_with_audio)
            elif isinstance(content, list):
                results.append(f"<|BOT|>{role}\n")
                for item in content:
                    if item["type"] == "text":
                        results.append(f"{item['text']}")
                    elif item["type"] == "audio":
                        audio = load_audio(item['audio'])
                        for i in range(0, audio.shape[0], 16000 * 25):
                            mel = log_mel_spectrogram(audio[i:i+16000*25], n_mels=128, padding=479)
                            mels.append(mel)
                            audio_tokens = "<audio_patch>" * compute_token_num(mel.shape[1])
                            results.append(f"<audio_start>{audio_tokens}<audio_end>")
                    elif item["type"] == "token":
                        results.append(item["token"])
                if msg.get('eot', True):
                    results.append('<|EOT|>')
            elif content is None:
                results.append(f"<|BOT|>{role}\n")
            else:
                raise ValueError(f"Unsupported content type: {type(content)}")
        # print(results)
        return results, mels


def _mel_filters(n_mels: int) -> torch.Tensor:
    """Load the mel filterbank matrix for projecting STFT into a Mel spectrogram."""
    assert n_mels in {80, 128}, f"Unsupported n_mels: {n_mels}"
    if n_mels == 128:
        return torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128))
    else:
        return torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=80))

def load_audio(file_path, target_rate=16000, max_length=None):
    """
    Open an audio file and read as mono waveform, resampling as necessary
    If max_length is provided, truncate the audio to that length
    """
    waveform, sample_rate = torchaudio.load(file_path)
    if sample_rate != target_rate:
        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_rate)(waveform)
    audio = waveform[0]  # get the first channel

    # Truncate audio if it exceeds max_length
    if max_length is not None and audio.shape[0] > max_length:
        audio = audio[:max_length]

    return audio

def log_mel_spectrogram(audio, n_mels=128, padding=479, device=None):
    """
    Compute the log-Mel spectrogram with specific padding for StepAudio
    """
    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio = torch.from_numpy(audio)
    if device is not None:
        audio = audio.to(device)
    if padding > 0:
        audio = F.pad(audio, (0, padding))
    window = torch.hann_window(400).to(audio.device)
    stft = torch.stft(audio, 400, 160, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2

    # Get mel filters and move to same device as magnitudes
    filters = _mel_filters(n_mels).to(magnitudes.device)
    mel_spec = filters @ magnitudes

    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec

def compute_token_num(max_feature_len):
    # First, audio goes through encoder:
    # 1. conv1: kernel=3, stride=1, padding=1 -> size unchanged
    # 2. conv2: kernel=3, stride=2, padding=1 -> size/2
    # 3. avg_pooler: kernel=2, stride=2 -> size/2
    # max_feature_len = max_feature_len - 2  # remove padding
    max_feature_len = (max_feature_len + 2 * 1 - 3) // 2 + 1
    # encoder_output_dim = (max_feature_len + 1) // 2 // 2  # after conv2 and avg_pooler
    encoder_output_dim = (max_feature_len - 2) // 2 + 1

    # Then through adaptor (parameters from config file):
    padding = 1
    kernel_size = 3  # from config: audio_encoder_config.kernel_size
    stride = 2      # from config: audio_encoder_config.adapter_stride
    adapter_output_dim = (encoder_output_dim + 2 * padding - kernel_size) // stride + 1
    return adapter_output_dim

def padding_mels(data: List[torch.Tensor]):
    """ Padding the data into batch data

    Parameters
    ----------
        data: List[Tensor], shape of Tensor (128, T)

    Returns:
    -------
        feats, feats lengths
    """
    sample = data
    assert isinstance(sample, list)
    feats_lengths = torch.tensor([s.size(1)-2 for s in sample],
                                dtype=torch.int32)
    feats = [s.t() for s in sample]
    padded_feats = pad_sequence(feats,
                                batch_first=True,
                                padding_value=0)

    return padded_feats.transpose(1, 2), feats_lengths


def save_silent_video(frames, output_path, fps=25):
    """Save silent video (image sequence only)"""
    height, width = frames.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)
    video_writer.release()
    print(f"Silent video saved to: {output_path}")

def merge_audio_video(video_path, audio_path, output_path, match_audio_duration=True):
    """
    Merge video and audio using FFmpeg

    Args:
        video_path: Input video path
        audio_path: Input audio path
        output_path: Output video path
        match_audio_duration: If True, crop video to match audio duration (default True)
    """
    # Crop video to match audio duration
    cmd = [
        'ffmpeg',
        '-y',  # Overwrite output file
        '-i', video_path,  # Input video
        '-i', audio_path,  # Input audio
        '-c:v', 'libx264',  # Video codec
        '-c:a', 'aac',      # Audio codec (MP4 compatible)
        '-b:a', '192k',     # Audio bitrate
        '-ar', '24000',     # Audio sample rate
        '-map', '0:v:0',    # Use video stream from first input
        '-map', '1:a:0',    # Use audio stream from second input
        '-shortest',        # Use shorter input as duration
        output_path
    ]
    subprocess.run(cmd, check=True)
    print(f"Merged video saved to: {output_path}")


def get_default_config():
    """Default configuration for A2-LLM inference"""
    return {
        'llm': {
            'llm_hidden_dim': 3584,
            'hidden_layer_index': -3
        },
        'connector': {
            'hidden_size': 768,
            'num_layers': 6,
            'num_heads': 12,
            'use_self_attn': True,
            'dropout': 0.1,
            'chunk_frames': 25,
            'latent_frames': 5,
            'vocab_size': 256,
            'num_quantizers': 6,
            'vae_channels': 256,
            'loss_weight': 1.0
        },
        'generation_params': {
            'max_new_tokens': 1500,
            'temperature': 0.7,
            'repetition_penalty': 1.05,
            'top_p': 0.9,
            'do_sample': True
        }
    }


def get_connector_config(config):
    """Extract connector configuration from full config"""
    return {
        'llm_dim': config['llm']['llm_hidden_dim'],
        'hidden_size': config['connector']['hidden_size'],
        'vocab_size': config['connector']['vocab_size'],
        'num_quantizers': config['connector']['num_quantizers'],
        'vae_channels': config['connector']['vae_channels'],
        'loss_weight': config['connector'].get('loss_weight', 1.0),
        'chunk_frames': config['connector']['chunk_frames'],
        'latent_frames': config['connector']['latent_frames'],
        'connector_depth': config['connector']['num_layers'],
        'num_heads': config['connector']['num_heads'],
        'use_self_attn': config['connector'].get('use_self_attn', False),
        'dropout': config['connector'].get('dropout', 0.1),
    }


def smooth_flame_params(
    flame_params: torch.Tensor,
    device: str = 'cuda',
    expression_window: int = None,
    pose_window: int = 7,
    jaw_window: int = None,
    eyelid_window: int = 3
) -> torch.Tensor:
    """
    Apply intelligent temporal smoothing to FLAME parameters

    Args:
        flame_params: [T, 58] FLAME parameters tensor
        device: Device for computation
        expression_window: Expression smoothing window (None = no smoothing)
        pose_window: Pose smoothing window (recommended 5-9)
        jaw_window: Jaw smoothing window (None = no smoothing)
        eyelid_window: Eyelid smoothing window (recommended 3-5)

    Returns:
        Smoothed FLAME parameters [T, 58]
    """
    if flame_params.shape[0] <= 1:
        return flame_params

    smoothed_params = flame_params.clone()

    def apply_gaussian_smoothing(params, kernel_size, sigma_ratio=6.0):
        if kernel_size is None or kernel_size <= 1:
            return params

        if kernel_size % 2 == 0:
            kernel_size += 1

        # Compute Gaussian kernel
        sigma = kernel_size / sigma_ratio
        x = torch.arange(kernel_size, dtype=torch.float32, device=device) - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()

        # Apply 1D convolution
        params_t = params.t().unsqueeze(0)
        padding = kernel_size // 2

        smoothed = F.conv1d(
            params_t,
            gauss.view(1, 1, -1).repeat(params_t.shape[1], 1, 1),
            padding=padding,
            groups=params_t.shape[1]
        )

        return smoothed.squeeze(0).t()[:params.shape[0]]

    # Apply smoothing to different parameter groups
    if expression_window is not None and expression_window > 1:
        smoothed_params[:, 0:50] = apply_gaussian_smoothing(
            flame_params[:, 0:50], expression_window, sigma_ratio=8.0
        )

    if pose_window is not None and pose_window > 1:
        smoothed_params[:, 50:53] = apply_gaussian_smoothing(
            flame_params[:, 50:53], pose_window, sigma_ratio=5.0
        )

    if jaw_window is not None and jaw_window > 1:
        smoothed_params[:, 53:56] = apply_gaussian_smoothing(
            flame_params[:, 53:56], jaw_window, sigma_ratio=8.0
        )

    if eyelid_window is not None and eyelid_window > 1:
        smoothed_params[:, 56:58] = apply_gaussian_smoothing(
            flame_params[:, 56:58], eyelid_window, sigma_ratio=8.0
        )

    return smoothed_params