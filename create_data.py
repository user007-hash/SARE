from __future__ import annotations
import sys, os, json, re
import json
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from tqdm import tqdm
import numpy as np
from common.args import args
from torch import LongTensor
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import get_model_name_from_path
import torch             
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split

from common.models import data_maps, sample_collators
from common.utils import ContinuousDataLoader

class PosNegData(Dataset):
    def __init__(self, vis_processor, tokenizer, max_len=512):
        self.vis_processor = vis_processor
        self.tokenizer     = tokenizer
        json_buffer = []         
        self.max_len       = max_len
        prompt1  = "Please describe the image."
        template = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions. "
        "USER: <image>\n{prompt} ASSISTANT:")
        self.model_prompt  = template.format(prompt=prompt1)
        
        with open("dataset/finetune/pos_neg_object.json") as f:
            raw_data = json.load(f)

        self.data = []
        for d in raw_data:
            image_path = os.path.join(args.image_dir_path, d["image"])
            image = self.vis_processor(
                Image.open(image_path).convert("RGB"),
                return_tensors="pt"
            )["pixel_values"].squeeze(0)          # shape [3, H, W]

            pos = d["position"]
            context, target = d["sentence"][:pos], d["sentence"][pos:]

            full_text = f"{self.model_prompt} {context}{target}"
            if not full_text.endswith(self.tokenizer.eos_token):
                full_text += self.tokenizer.eos_token

            enc = self.tokenizer(
                full_text,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt"
            )
            input_ids = enc["input_ids"].squeeze(0)
            labels    = input_ids.clone()

            input_len = len(self.tokenizer(
                f"{self.model_prompt} {context}",
                truncation=True,
                max_length=max_len,
                add_special_tokens=False
            )["input_ids"])
            labels[:input_len] = -100

            self.data.append({
                "image": image,           # Tensor [3,H,W]
                "input_ids": input_ids,   # LongTensor [L]
                "labels":   labels,       # LongTensor [L]  -100 表示不计算 loss
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
def process_pos_neg(image: str, caption: str, objects: str) -> list[dict[str, str | int]] | None:
    results = []
    obj_list = [obj.strip("[]") for obj in objects.split(args.object_splitter)]
    for obj in obj_list:         
        if args.unlearn_target == "object":
            index = caption.find(obj)
            assert index != -1, f"object '{obj}' not found in caption"
            results.append(
                {
                    "image": image,
                    "sentence": caption[: index + len(obj)],
                    "position": index
                }
            )
            print(f"[process_pos_neg] image={image}, results={results}")
        else:
            raise NotImplementedError(f"unknown unlearn_target: {args.unlearn_target}")
    return results

def load_datasets(vis_processor,tokenizer):
    dataset = PosNegData(vis_processor,tokenizer)
    return dataset

def main():
    # load the llava model (unmodified)
    disable_torch_init()
    model_path = "checkpoints/llava-v1.5-7b"
    model_base = None
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, model_base, model_name)
    
    with open("dataset/finetune/caption1.txt", "r") as f:
        captions = f.read().splitlines()
    captions_d = {}
    with open("dataset/finetune/caption1.txt") as f:
        for line in f:
            line = line.strip()             
            if not line:
                continue
            name, caption = line.split("###", 1)  
            captions_d[name.strip()] = caption.strip()
    with open("dataset/finetune/object1.txt", "r") as f:
        objects = f.read().splitlines()
    pos_neg  = []
    for sample in tqdm(objects, total=len(objects)):
        image_name, _, object1 = sample.split(args.column_splitter)
        caption = captions_d[image_name]

        result = process_pos_neg(image_name, caption, object1)
        if result is not None:
            pos_neg.extend(result)
    with open("dataset/finetune/pos_neg_sentence.json", "w") as f:
        json.dump(pos_neg, f, indent=2)
    # load the llava model (unmodified)
    load_datasets(image_processor,tokenizer)

if __name__ == "__main__":
    main()
