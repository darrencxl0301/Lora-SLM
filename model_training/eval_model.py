import argparse
import random
import time
import numpy as np
import torch
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM,T5TokenizerFast
from model.model import MiniMindLM
from model.LMConfig import LMConfig
from model.model_lora import *

warnings.filterwarnings('ignore')



def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained("model/mistral_tokenizer")
    if args.load == 0:
        moe_path = '_moe' if args.use_moe else ''
        modes = {0: 'pretrain', 1: 'sft', 2: 'rlhf', 3: 'reason'}
        # ckp = f'./{args.out_dir}/{modes[args.model_mode]}_{args.dim}{moe_path}.pth'
        ckp = f'./{args.out_dir}/pretrain_structured_1b_latest.pth'

        model = MiniMindLM(LMConfig(
            dim=args.dim,
            n_layers=args.n_layers,
            max_seq_len=args.max_seq_len,
            use_moe=args.use_moe
        ))

        # Load the checkpoint
        checkpoint = torch.load(ckp, map_location=args.device)
        
        # Check if the model weights are nested under 'model' key
        if 'model' in checkpoint:
            # Extract just the model weights
            state_dict = checkpoint['model']
        else:
            # Use the entire checkpoint as is
            state_dict = checkpoint
            
        # Load the state dict
        model.load_state_dict({k: v for k, v in state_dict.items() if 'mask' not in k}, strict=True)

        if args.lora_name != 'None':
            print("lora")
            apply_lora(model)
            load_lora(model, f'./{args.out_dir}/lora/lora_hr_768.pth')#{args.lora_name}_{args.dim}
    else:
        transformers_model_path = './MiniMind2'
        tokenizer = AutoTokenizer.from_pretrained(transformers_model_path)
        model = AutoModelForCausalLM.from_pretrained(transformers_model_path, trust_remote_code=True)
    print(f'MiniMind Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} (Million)')
    return model.eval().to(args.device), tokenizer


def get_prompt_datas(args):
    if args.model_mode == 0:
        # These are the prompts for testing pretraining capabilities (not for full conversation).
        prompt_datas = [
            'All employee must',
            'The main function of brain is',
            'The principle of gravity',
            'The highest mountain is',
            'Communication is a skill',
            'The largest animal is',
            'A healthy diet must'
        ]
    else:
        if args.lora_name == 'None':
            # These are used for normal chatbot interactions when LoRA (Low-Rank Adaptation) is not applied.
            prompt_datas = [
                'Introduce the history of the United States, please.'
            ]
        else:
            # If LoRA fine-tuning is used, specific prompts are selected based on the LoRA category:
            lora_prompt_datas = {
                'lora_identity': [
                    "What is your name"
                ],
                'lora_hr': [
                  "How can HR ensure diversity and inclusion in the workplace?",
                  "What are the key components of an effective employee handbook?",
                  "How should HR handle workplace harassment complaints?",
                  "What are the common labor laws HR professionals should be aware of?",
                  "How can HR ensure fair and unbiased hiring practices?"
                ],
            }
            prompt_datas = lora_prompt_datas[args.lora_name]

    return prompt_datas


# Setting a fixed random seed
def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Chat with MiniMind")
    parser.add_argument('--lora_name', default='lora_hr', type=str)
    parser.add_argument('--out_dir', default='out', type=str)
    parser.add_argument('--temperature', default=0.85, type=float)
    parser.add_argument('--top_p', default=0.85, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    # max_seq_len (maximum allowed input length) does not mean the model has the capability to handle long texts; 
    # it is only used to prevent input truncation issues in the QA process.
    # MiniMind2-moe (145M)：(dim=640, n_layers=8, use_moe=True)
    # MiniMind2-Small (26M)：(dim=512, n_layers=8)
    # MiniMind2 (104M)：(dim=768, n_layers=16)
    parser.add_argument('--dim', default=768, type=int)
    parser.add_argument('--n_layers', default=16, type=int)
    parser.add_argument('--max_seq_len', default=1024, type=int)
    parser.add_argument('--use_moe', default=False, type=bool)
    # Handling Chat History
    # Needs to be even (e.g., [User question, Model response] is one set).0 means no historical conversation is carried forward.
    # If the model is not fine-tuned for extended context, performance may degrade for longer conversations.
    parser.add_argument('--history_cnt', default=0, type=int)
    parser.add_argument('--stream', default=True, type=bool)
    parser.add_argument('--load', default=0, type=int, help="0: Native torch weight，1: Load with transformers")
    parser.add_argument('--model_mode', default=1, type=int,
                        help="0: Pre-Train Model，1: SFT-Chat Model，2: RLHF-Chat Model，3: Reason Model")
    args = parser.parse_args()

    model, tokenizer = init_model(args)

    prompts = get_prompt_datas(args)
    test_mode = int(input('[0] Auto test\n[1] Manual test\n'))
    messages = []
    for idx, prompt in enumerate(prompts if test_mode == 0 else iter(lambda: input('👶: '), '')):
        # setup_seed(random.randint(0, 2048))
        setup_seed(2025)  # If you want to ensure consistent output each time, replace this with a **fixed** random seed.
        if test_mode == 0: print(f'👶: {prompt}')

        messages = messages[-args.history_cnt:] if args.history_cnt else []
        messages.append({"role": "user", "content": prompt})

        new_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )[-args.max_seq_len + 1:] if args.model_mode != 0 else (tokenizer.bos_token + prompt)

        answer = new_prompt
        with torch.no_grad():
            x = torch.tensor(tokenizer(new_prompt)['input_ids'], device=args.device).unsqueeze(0)
            outputs = model.generate(
                x,
                eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=args.max_seq_len,
                temperature=args.temperature,
                top_p=args.top_p,
                stream=True,
                pad_token_id=tokenizer.pad_token_id
            )

            print('🤖️: ', end='')
            try:
                if not args.stream:
                    print(tokenizer.decode(outputs.squeeze()[x.shape[1]:].tolist(), skip_special_tokens=True), end='')
                else:
                    history_idx = 0
                    for y in outputs:
                        answer = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
                        if (answer and answer[-1] == '�') or not answer:
                            continue
                        print(answer[history_idx:], end='', flush=True)
                        history_idx = len(answer)
            except StopIteration:
                print("No answer")
            print('\n')

        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()