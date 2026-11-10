import json
import torch
import numpy as np
from torch.utils.data import Dataset
from utils.utils import log_mel_spectrogram, padding_mels, compute_token_num, load_audio
from transformers import AutoTokenizer
import s3tokenizer
from modules.token2wav import Token2wav
import math


def create_aqaa_prompt_structure(item: dict) -> dict:
    ''
    input_audio_path = item["audios"][0]
    output_audio_path = item["audios"][1]
    return {
        "input" : [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "human", "content": [{"type": "audio", "audio": input_audio_path}]},
        {"role": "assistant", "content": "<tts_start>", "eot": False},
    ],
        "output" : output_audio_path
    }


def create_aqaaf(item: dict) -> dict:
    '{\'source\': \'data/local/00374.json\',\n    \'answer_text\': "I make play dates all the time. I just actually set up one literally before I walked out here. And it\'s awesome to...",\n    \'emotion\': \'happy\',\n    \'answer_audio\': \'data/local/00374.wav\',\n    \'answer_flame\': \'data/local/00374.npy\',\n    \'question_text\': \'How do you typically organize social activities for your children?\',\n    \'question_audio\': \'data/local/question_0.wav\'}'
    result = {}
    result["input"] = [
        {"role": "system", "content": "Please repeat the following sentence, paying attention to the accurate matching of tone and facial expression."},
        {"role": "human", "content": [{"type": "audio", "audio": item["answer_audio"]}]},
        {"role": "assistant", "content": "<tts_start>", "eot": False},
    ]
    result["output"] = {
        "answer_audio": item["answer_audio"],
        "answer_text": item["answer_text"],
        "answer_flame": item["answer_flame"]
    }

    return result

def create_repeat(item: dict) -> dict:
    '{"answer_text": "are struggling just to pay their bills or put food on the table much",\n    "flame": "data/local/coefficients.npy",\n    "answer_audio": "data/local/000.flac"}'
    result = {}
    result["input"] = [
        {"role": "system", "content": "Please repeat the following sentence, paying attention to the accurate matching of tone and facial expression."},
        {"role": "human", "content": [{"type": "audio", "audio": item["answer_audio"]}]},
        {"role": "assistant", "content": "<tts_start>", "eot": False},
    ]
    # result["output"] = {
    #     "answer_text": item["answer_text"],
    #     "answer_flame": item["answer_flame"]
    # }
    result["output"] = {
        "answer_audio": item["answer_audio"],
        "answer_text": item["answer_text"],
        "answer_flame": item["answer_flame"]
    }

    return result


def create_multitask_prompt(item: dict) -> dict:
    '{\n        "emotion": "sad",\n        "answer_audio": "/path/to/audio.wav",\n    }'
    task_type = item.get("task_type") or item.get("task", "repeat")

    task_prompts = {
        "asr_cn": "请识别音频中的中文语音内容，并用相同的语气重复，注意语气和表情的自然表达。",
        "asr_en": "Please recognize the English speech in the audio and repeat it with the same tone.",
        "qa_cn": "请根据问题用中文回答，注意语气和表情的自然表达。",
        "qa_en": "Please answer the question in English with natural tone and expression.",
        "en_qa": "Please answer the question in English with natural tone and expression.",
        "translation_zh2en": "Please translate the Chinese speech into English while maintaining the emotion and tone.",
        "translation_en2zh": "请将英语语音翻译成中文，同时保持情感和语气。",
        "text_translation": "Please translate the text while maintaining the emotion and tone.",
        "audio_translation": "Please translate the audio while maintaining the emotion and tone.",
        "aqaa": "Please answer the question in a natural and expressive way with appropriate emotion and facial expressions.",
        "repeat": "Please repeat the following sentence, paying attention to the accurate matching of tone and facial expression.",
        "tts": "Please read the following text with natural tone and appropriate facial expression.",
    }

    system_prompt = task_prompts.get(task_type, task_prompts["repeat"])

    question_audio = item.get("question_audio")
    question_text = item.get("question_text")
    input_type = item.get("input_type", "audio")

    result = {}
    result["input"] = [
        {"role": "system", "content": system_prompt},
    ]

    if question_audio is not None and input_type == "audio":
        result["input"].append({
            "role": "human",
            "content": [{"type": "audio", "audio": question_audio}]
        })
    elif question_text is not None and (question_audio is None or input_type == "text"):
        result["input"].append({
            "role": "human",
            "content": question_text
        })
    else:
        result["input"].append({
            "role": "human",
            "content": [{"type": "audio", "audio": item["answer_audio"]}]
        })

    result["input"].append({
        "role": "assistant",
        "content": "<tts_start>",
        "eot": False
    })

    result["output"] = {
        "answer_audio": item["answer_audio"],
        "answer_text": item["answer_text"],
        "answer_flame": item.get("answer_flame", item.get("flame"))
    }

    return result

class LoraFinetuneDataset(Dataset):
    def __init__(self, dataset_path: str, tokenizer: AutoTokenizer, audio_tokenizer_path: str, audio_token_offset: int = 151696, patch_len = 25, max_samples = None):
        self.dataset_path = dataset_path
        self.text_tokenizer = tokenizer
        self.audio_token_offset = audio_token_offset
        self.audio_tokenizer = s3tokenizer.load_model(audio_tokenizer_path)
        self.patch_len = patch_len

        self.eot_id = self.text_tokenizer.eos_token_id

        self.data = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            try:
                # json
                self.data = json.load(f)
                # self.data = self.data[:5000]
            except json.JSONDecodeError:
                # jsonl
                f.seek(0)
                self.data = [json.loads(line) for line in f if line.strip()]

        if max_samples is not None and max_samples > 0:
            original_size = len(self.data)
            self.data = self.data[:max_samples]
            print(f"Dataset limited to {len(self.data)} samples (original: {original_size})")


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        if "task_type" in item or "task" in item:
            messages = create_multitask_prompt(item)
        else:
            messages = create_repeat(item)

        input_data = messages["input"]
        output_data = messages["output"]
        
        processed_prompt, input_mel = self.apply_chat_template(input_data)
        
        prompt_ids = []
        for msg in processed_prompt:
            if isinstance(msg, str):
                token_list = self.text_tokenizer(text=msg, add_special_tokens=False)["input_ids"]
                prompt_ids.extend(token_list)
            elif isinstance(msg, list):
                prompt_ids.extend(msg)
            else:
                raise ValueError(f"Unsupported content type: {type(msg)}")

        if not input_mel:
            input_mel = None

        audio = s3tokenizer.load_audio(output_data["answer_audio"], sr=16000)
        output_mels = s3tokenizer.log_mel_spectrogram(audio)
        output_mels, output_mels_lens = s3tokenizer.padding([output_mels])
        output_audio_token_ids, _ = self.audio_tokenizer.quantize(output_mels, output_mels_lens)
        output_audio_token_ids = output_audio_token_ids.squeeze(0).tolist()
        output_audio_token_ids = [t + self.audio_token_offset for t in output_audio_token_ids]

        output_text_token_ids = self.text_tokenizer(text=output_data["answer_text"], add_special_tokens=False)["input_ids"]

        answer_flame_path = output_data.get("answer_flame")
        if answer_flame_path is not None:
            flames = np.load(answer_flame_path)
            if flames.dtype == np.float64:
                flames = flames.astype(np.float32)
            orig_len = flames.shape[0]
            target_len = math.ceil(orig_len / self.patch_len) * self.patch_len
            num_padding = target_len - orig_len

            if num_padding > 0:
                flames = np.pad(flames, ((0, num_padding), (0, 0)), mode='constant')
        else:
            flames = None

        

        mixed_tokens = []
        audio_mask = []
        text_token_iter = iter(output_text_token_ids)
        audio_token_iter = iter(output_audio_token_ids)
        text_padding_token = 151695 # "<tts_pad>"

        while True:
            try:
                # Add one text token
                text_token = next(text_token_iter)
                mixed_tokens.append(text_token)
                audio_mask.append(0)
            except StopIteration:
                # If text tokens run out, pad with the specified token
                mixed_tokens.append(text_padding_token)
                audio_mask.append(0)

            # Add four audio tokens
            try:
                for _ in range(4):
                    mixed_tokens.append(next(audio_token_iter))
                    audio_mask.append(1)
            except StopIteration:
                # If audio tokens run out, stop the loop
                break
        
        # The final input_ids are the prompt followed by the mixed tokens and the EOT token.
        final_input_ids = prompt_ids + mixed_tokens + [self.eot_id]
        prompt_len = len(prompt_ids)
        # The labels for the prompt part are -100, followed by the mixed tokens and EOT.
        final_labels = ([-100] * prompt_len) + mixed_tokens + [self.eot_id]
        final_audio_mask = ([0] * prompt_len) + audio_mask + [0]

        result = {
            "input_mel": input_mel,
            "input_ids": torch.tensor(final_input_ids, dtype=torch.long),
            "labels": torch.tensor(final_labels, dtype=torch.long),
            "audio_mask": torch.tensor(final_audio_mask, dtype=torch.bool),
        }

        if flames is not None:
            result["flames"] = torch.from_numpy(flames)
            result["is_dummy_flame"] = False
        else:
            chunk_size = self.patch_len  # 25
            estimated_len = len(output_audio_token_ids) // 4
            dummy_len = ((estimated_len + chunk_size - 1) // chunk_size) * chunk_size
            dummy_len = max(chunk_size, dummy_len)
            result["flames"] = torch.zeros((dummy_len, 58), dtype=torch.float32)
            result["is_dummy_flame"] = True

        return result

    def apply_chat_template(self, messages: list):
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
    

def collate_fn(batch: list) -> dict:
    ''
    text_pad_id = 151643
    label_pad_id = -100

    input_ids_list = [item["input_ids"] for item in batch]
    labels_list = [item["labels"] for item in batch]
    audio_mask_list = [item["audio_mask"] for item in batch if "audio_mask" in item]
    mels_list = []

    flames_list = [item["flames"] for item in batch]
    is_dummy_flame_list = [item.get("is_dummy_flame", False) for item in batch]

    for item in batch:
        if item["input_mel"] is not None:
            if isinstance(item["input_mel"], (list, tuple)):
                mels_list.extend(item["input_mel"])
            else:
                mels_list.append(item["input_mel"])

    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=text_pad_id
    )
    padded_labels = torch.nn.utils.rnn.pad_sequence(
        labels_list, batch_first=True, padding_value=label_pad_id
    )

    # ---- audio_mask padding ----
    padded_audio_mask = None
    if audio_mask_list:
        padded_audio_mask = torch.nn.utils.rnn.pad_sequence(
            audio_mask_list, batch_first=True, padding_value=0
        ).bool()

    attention_mask = (padded_input_ids != text_pad_id).long()

    padded_mels, mel_lengths = padding_mels(mels_list) if mels_list else (None, None)
    
    if flames_list and len(flames_list) > 1:
        max_len = max(flame.shape[0] for flame in flames_list)
        batch_size = len(flames_list)
        feature_dim = flames_list[0].shape[1]
        
        padded_flames = torch.zeros(batch_size, max_len, feature_dim, dtype=flames_list[0].dtype)
        
        for i, flame in enumerate(flames_list):
            seq_len = flame.shape[0]
            padded_flames[i, :seq_len] = flame
            if seq_len < max_len:
                last_vector = flame[-1]
                padded_flames[i, seq_len:] = last_vector.unsqueeze(0).expand(max_len - seq_len, -1)
    else:
        padded_flames = torch.nn.utils.rnn.pad_sequence(
            flames_list, batch_first=True, padding_value=0
        ) if flames_list else None

    # padded_flames = torch.nn.utils.rnn.pad_sequence(
    #     flames_list, batch_first=True, padding_value=0
    # ) if flames_list else None


    result = {
        "input_ids": padded_input_ids,
        "attention_mask": attention_mask,
        "labels": padded_labels,
    }
    if padded_audio_mask is not None:
        result["audio_mask"] = padded_audio_mask  # (B, T)
    if padded_mels is not None:
        result["wavs"] = padded_mels
        result["wav_lens"] = mel_lengths

    # 🔥 CRITICAL FIX: Always include flames in result
    result["flames"] = padded_flames

    result["is_dummy_flame"] = any(is_dummy_flame_list)

    return result
