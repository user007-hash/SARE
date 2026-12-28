from __future__ import annotations
from functools import partial

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
from .base import UnlearnDataset, unlearncollector
#from common.args import args
from .models import data_maps, sample_collators

#----------------正负幻觉样本对数据---------------------
class PosNegData(Dataset):
    def __init__(self, vis_processor, score_filter):
        "score_filter: <0 negative, >0 positive, =0 all"
        super(PosNegData, self).__init__()
        self.score_filter = score_filter
        #self.score_filter1 = score_filter
        '''
        从全局 args 里取当前模型的 训练 prompt 模板，例如
        "Describe this image in one sentence: {}"。
        '''
        #self.model_prompt = getattr(args, f"{args.model}_train_prompt")
        prompt1  = "Please describe the image." 
        template = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions. "
        "USER: <image>\n{prompt} ASSISTANT:")

        prompt_text = template.format(prompt=prompt1)
        self.model_prompt = prompt_text
        self.vis_processor = vis_processor
        print("constructing dataset ...")
        with open("../dataset/pos_neg.json", "r") as f:
            data: list[dict[str, str | int]] = json.load(f)
            print("Pos-neg-length:",len(data))
        self.data = []
        
        for d in data:
            if score_filter <= 0 and d["score"] < 23:
                self.data.append(d)
            elif score_filter >= 0 and d["score"] > 32:
                self.data.append(d)
        self.data = self.data
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
    
        retry = 0
        while retry < len(self.data):
            sample = self.data[(index + retry) % len(self.data)]
            image_path = os.path.join(
                "../dataset/images",
                sample["image"]
            )

            if os.path.isfile(image_path):
                try:
                    with Image.open(image_path) as img:
                        image = self.vis_processor(img.convert("RGB"))
                except Exception:          
                    retry += 1
                    continue
                break
            else:                        
                retry += 1
        else:
            raise RuntimeError(f"No valid image found for index {index}")

        print("image_id",sample["image"])
        pos = sample["position"]
        context, target = sample["sentence"][:pos], sample["sentence"][pos:]

        return data_maps["llava"](
            {
                "image": image,
                # this should be the full instruction, as prompt template in train cfg is {}
                "input": f"{self.model_prompt} {context}",
                "output": target,
                "score": sample["score"],
            },
            add_end_sym=False,
        )

class SentenceData(Dataset):
    def __init__(self, vis_processor):
        super(SentenceData, self).__init__()
       
        prompt1  = "Please describe the image." 
        template = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions. "
        "USER: <image>\n{prompt} ASSISTANT:")

        prompt_text = template.format(prompt=prompt1)
        self.model_prompt = prompt_text
        self.vis_processor = vis_processor
        print("constructing dataset ...")

        with open("../dataset/sentences.json", "r") as f:
            data: list[dict[str, str | float]] = json.load(f)
            print("sentence_length:",len(data))
 
        self.data = [d for d in data if d["min"] > 23 and d["mean"] > 27.5]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        retry = 0
        while retry < len(self.data):
            sample = self.data[(index + retry) % len(self.data)]
            image_path = os.path.join(
                "../dataset/images",
                sample["image"]
            )

            if os.path.isfile(image_path):
                try:
                    with Image.open(image_path) as img:
                        image = self.vis_processor(img.convert("RGB"))
                except Exception:         
                    retry += 1
                    continue
                break
            else:                        
                retry += 1
        else:
            raise RuntimeError(f"No valid image found for index {index}")

        return data_maps["llava"](
            {"image": image, "input": self.model_prompt, "output": sample["sentence"], "score": sample["mean"]},
        )

def load_datasets(vis_processor,tokenizer):
    dataset_seed = 8888
    self_retain = False
    dataset1 = PosNegData(vis_processor, -1)
    print("Neg-data-length",len(dataset1))
    dataset2 = PosNegData(vis_processor, 1)
    print("Pos-data-length",len(dataset2))
    dataset3 = SentenceData(vis_processor)
    print("Sentence-length",len(dataset3))
    forget_ratio = 1.0
    unlearn_dataset = UnlearnDataset(
        dataset1, dataset2, dataset3,
        forget_ratio,   
        dataset_seed, 
        self_retain,  
    )
    unlearn_collator = partial(unlearncollector, tokenizer=tokenizer, ignore_value=-100)

    return unlearn_dataset, unlearn_collator
    '''
    {
    "input_ids": torch.LongTensor([   1,  872,  345, ..., 2]),       
    "attention_mask": torch.LongTensor([1, 1, 1, ..., 1]),            
    "labels": torch.LongTensor([   1,  872,  345, ..., 2]),          
    "image": tensor or list of tensors,                               
    }
    '''
