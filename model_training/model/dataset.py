import json
import random
import re

import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
from sklearn.model_selection import train_test_split
import os
import ast

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        text = f"{self.tokenizer.bos_token}{str(sample['text'])}{self.tokenizer.eos_token}"
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding.input_ids.squeeze()
        loss_mask = (input_ids != self.tokenizer.pad_token_id)

        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)
        return X, Y, loss_mask


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        self.bos_id = tokenizer('<s>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('</s>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """构建符合ChatML格式的对话"""
        messages = []
        for i, turn in enumerate(conversations):
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

    def _generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示
        prompt = self._create_chat_prompt(sample['conversations'])
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))

        # 生成动态损失掩码
        loss_mask = self._generate_loss_mask(input_ids)

        # 构建训练数据
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)  # 对齐预测位置

        return X, Y, loss_mask


class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer('<s>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('</s>', add_special_tokens=False).input_ids
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = []
            for line in f:
                line = line.strip()
                obj = json.loads(line)
                self.data.append(obj)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        chosen = item['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = item['rejected']  # 同上
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self._generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self._generate_loss_mask(rejected_input_ids)
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def _generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class PPODataset(torch.utils.data.Dataset):
    def __init__(self, data_path, tokenizer, max_length=2048):
        super().__init__()
        self.data = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data - assuming format has prompt field
        with open(data_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                self.data.append(item["prompt"])  # Only need prompts
                
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        prompt = self.data[idx]
        inputs = self.tokenizer(prompt, 
                              return_tensors="pt",
                              max_length=self.max_length,
                              truncation=True,
                              padding="max_length")
        
        return {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "prompt": prompt
        }


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        self.bos_id = tokenizer('<s>assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer('</s>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """构建符合ChatML格式的对话"""
        messages = []
        answer = ''
        for i, turn in enumerate(conversations):
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
            answer = turn['content']
        return self.tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        ), answer

    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示
        prompt, answer = self._create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': answer
        }


class QwenSFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        
        # For Qwen2.5, use proper ChatML tokens
        self.im_start = "<|im_start|>"
        self.im_end = "<|im_end|>"
        self.assistant_start = "<|im_start|>assistant\n"
        
        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    if 'conversations' in data:
                        samples.append(data)
                except Exception as e:
                    print(f"Error loading line {line_num}: {e}")
                    continue
        return samples

    def _create_chat_prompt(self, conversations):
        """Build proper ChatML format conversation"""
        # Extract messages with proper roles
        messages = []
        for conv in conversations:
            role = conv.get('role', 'user')
            content = conv.get('content', '')
            if role and content:
                messages.append({"role": role, "content": content})
        
        # Apply chat template
        if messages:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
        else:
            return ""

    def _generate_loss_mask(self, input_ids, text):
        """Generate loss mask for assistant responses only"""
        loss_mask = [0] * len(input_ids)
        
        try:
            # Find assistant response positions in the text
            assistant_positions = []
            start_pos = 0
            
            while True:
                # Find next assistant start
                assistant_pos = text.find(self.assistant_start, start_pos)
                if assistant_pos == -1:
                    break
                
                # Find the end of this assistant response
                content_start = assistant_pos + len(self.assistant_start)
                end_pos = text.find(self.im_end, content_start)
                
                if end_pos != -1:
                    assistant_positions.append((content_start, end_pos))
                    start_pos = end_pos + len(self.im_end)
                else:
                    # If no end found, take rest of text
                    assistant_positions.append((content_start, len(text)))
                    break
            
            # Convert text positions to token positions
            for content_start, content_end in assistant_positions:
                # Tokenize up to assistant content start
                prefix_tokens = self.tokenizer(text[:content_start])['input_ids']
                
                # Tokenize up to assistant content end  
                full_tokens = self.tokenizer(text[:content_end])['input_ids']
                
                # Mark assistant tokens for loss calculation
                start_idx = len(prefix_tokens)
                end_idx = len(full_tokens)
                
                # Ensure indices are within bounds
                start_idx = max(0, min(start_idx, len(loss_mask)))
                end_idx = max(start_idx, min(end_idx, len(loss_mask)))
                
                # Set mask to 1 for assistant response tokens
                for i in range(start_idx, end_idx):
                    if i < len(loss_mask):
                        loss_mask[i] = 1
                        
        except Exception as e:
            print(f"Error generating loss mask: {e}")
            # Fallback: train on last 1/3 of sequence
            fallback_start = len(loss_mask) * 2 // 3
            for i in range(fallback_start, len(loss_mask)):
                loss_mask[i] = 1
        
        # Ensure we have at least some tokens to train on
        if sum(loss_mask) == 0:
            # Fallback: train on last 20% of tokens
            fallback_start = max(0, len(loss_mask) - len(loss_mask) // 5)
            for i in range(fallback_start, len(loss_mask)):
                loss_mask[i] = 1
                
        return loss_mask

    def __getitem__(self, index):
        sample = self.samples[index]
        
        # Build conversation prompt
        prompt_text = self._create_chat_prompt(sample['conversations'])
        
        if not prompt_text:
            print(f"Warning: Empty prompt for sample {index}")
            # Return a dummy sample
            dummy_ids = [self.tokenizer.eos_token_id] * (self.max_length - 1)
            return (
                torch.tensor(dummy_ids, dtype=torch.long),
                torch.tensor(dummy_ids, dtype=torch.long), 
                torch.tensor([1] * len(dummy_ids), dtype=torch.float)
            )
        
        # Tokenize the full conversation
        input_ids = self.tokenizer(prompt_text)['input_ids']
        
        # Truncate if too long
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            prompt_text = self.tokenizer.decode(input_ids)
        
        # Pad if too short
        if len(input_ids) < self.max_length:
            pad_token = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            input_ids += [pad_token] * (self.max_length - len(input_ids))
        
        # Generate loss mask
        loss_mask = self._generate_loss_mask(input_ids, prompt_text)
        
        # Create input/target pairs (shifted by 1)
        X = torch.tensor(input_ids[:-1], dtype=torch.long)  # Input sequence
        Y = torch.tensor(input_ids[1:], dtype=torch.long)   # Target sequence (shifted)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.float)  # Align with targets
        
        # Debug info for first few samples
        if index < 3:
            print(f"Sample {index}: loss_mask sum = {loss_mask.sum().item():.0f}/{len(loss_mask)}")
        
        return X, Y, loss_mask


class LlamaSFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        
        # Set pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    if 'conversations' in data:
                        samples.append(data)
                except Exception as e:
                    print(f"Error loading line {line_num}: {e}")
                    continue
        return samples

    def _create_chat_prompt(self, conversations):
        """Build proper chat format conversation for Llama 3.2"""
        # Extract messages with proper roles
        messages = []
        for conv in conversations:
            role = conv.get('role', 'user')
            content = conv.get('content', '')
            if role and content:
                messages.append({"role": role, "content": content})
        
        # Check if tokenizer has chat template
        if hasattr(self.tokenizer, 'chat_template') and self.tokenizer.chat_template is not None:
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
            except Exception as e:
                print(f"Chat template failed: {e}, falling back to manual format")
                
        # Fallback: Manual chat formatting for Llama 3.2
        if messages:
            formatted_text = ""
            for message in messages:
                role = message.get('role', 'user')
                content = message.get('content', '')
                
                if role == 'user':
                    formatted_text += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
                elif role == 'assistant':
                    formatted_text += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
                elif role == 'system':
                    formatted_text += f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
            
            return formatted_text
        else:
            return ""

    def _generate_loss_mask(self, input_ids, text):
        """Generate loss mask for assistant responses only"""
        loss_mask = [0] * len(input_ids)
        
        try:
            # For Llama 3.2, find assistant responses
            assistant_marker = "<|start_header_id|>assistant<|end_header_id|>"
            
            # Find assistant response positions in the text
            assistant_positions = []
            start_pos = 0
            
            while True:
                # Find next assistant start
                assistant_pos = text.find(assistant_marker, start_pos)
                if assistant_pos == -1:
                    break
                
                # Find the content after the assistant marker (skip the newlines)
                content_start = assistant_pos + len(assistant_marker)
                # Skip potential newlines
                while content_start < len(text) and text[content_start] in ['\n', ' ']:
                    content_start += 1
                
                # Find the end of this assistant response (next role or eot_id)
                next_user_pos = text.find("<|start_header_id|>user<|end_header_id|>", content_start)
                next_system_pos = text.find("<|start_header_id|>system<|end_header_id|>", content_start)
                eot_pos = text.find("<|eot_id|>", content_start)
                
                # Find the earliest end marker
                end_candidates = [pos for pos in [next_user_pos, next_system_pos, eot_pos] if pos != -1]
                if end_candidates:
                    content_end = min(end_candidates)
                    # Include the eot_id token in training if it's the end marker
                    if content_end == eot_pos:
                        content_end += len("<|eot_id|>")
                else:
                    content_end = len(text)
                
                assistant_positions.append((content_start, content_end))
                start_pos = content_end
            
            # Convert text positions to token positions
            for content_start, content_end in assistant_positions:
                # Tokenize up to assistant content start
                prefix_tokens = self.tokenizer(text[:content_start], add_special_tokens=False)['input_ids']
                
                # Tokenize up to assistant content end  
                full_tokens = self.tokenizer(text[:content_end], add_special_tokens=False)['input_ids']
                
                # Mark assistant tokens for loss calculation
                start_idx = len(prefix_tokens)
                end_idx = len(full_tokens)
                
                # Ensure indices are within bounds
                start_idx = max(0, min(start_idx, len(loss_mask)))
                end_idx = max(start_idx, min(end_idx, len(loss_mask)))
                
                # Set mask to 1 for assistant response tokens
                for i in range(start_idx, end_idx):
                    if i < len(loss_mask):
                        loss_mask[i] = 1
                        
        except Exception as e:
            print(f"Error generating loss mask: {e}")
            # Fallback: train on last 1/3 of sequence
            fallback_start = len(loss_mask) * 2 // 3
            for i in range(fallback_start, len(loss_mask)):
                loss_mask[i] = 1
        
        # Ensure we have at least some tokens to train on
        if sum(loss_mask) == 0:
            # Fallback: train on last 20% of tokens
            fallback_start = max(0, len(loss_mask) - len(loss_mask) // 5)
            for i in range(fallback_start, len(loss_mask)):
                loss_mask[i] = 1
                
        return loss_mask

    def __getitem__(self, index):
        sample = self.samples[index]
        
        # Build conversation prompt
        prompt_text = self._create_chat_prompt(sample['conversations'])
        
        if not prompt_text:
            print(f"Warning: Empty prompt for sample {index}")
            # Return a dummy sample
            dummy_ids = [self.tokenizer.eos_token_id] * (self.max_length - 1)
            return (
                torch.tensor(dummy_ids, dtype=torch.long),
                torch.tensor(dummy_ids, dtype=torch.long), 
                torch.tensor([1] * len(dummy_ids), dtype=torch.float)
            )
        
        # Tokenize the full conversation
        input_ids = self.tokenizer(prompt_text)['input_ids']
        
        # Truncate if too long
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            prompt_text = self.tokenizer.decode(input_ids)
        
        # Pad if too short
        if len(input_ids) < self.max_length:
            pad_token = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            input_ids += [pad_token] * (self.max_length - len(input_ids))
        
        # Generate loss mask
        loss_mask = self._generate_loss_mask(input_ids, prompt_text)
        
        # Create input/target pairs (shifted by 1)
        X = torch.tensor(input_ids[:-1], dtype=torch.long)  # Input sequence
        Y = torch.tensor(input_ids[1:], dtype=torch.long)   # Target sequence (shifted)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.float)  # Align with targets
        
        # Debug info for first few samples
        if index < 3:
            print(f"Sample {index}: loss_mask sum = {loss_mask.sum().item():.0f}/{len(loss_mask)}")
        
        return X, Y, loss_mask



if __name__ == "__main__":
    pass