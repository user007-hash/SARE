from __future__ import annotations
import os, sys, torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from io import TextIOWrapper
from PIL import Image
from tqdm import tqdm
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoProcessor, CLIPImageProcessor
from torch.utils.data import DataLoader, Dataset
from common.models import model_loaders, generators
from common.args import args
from evaluate.eval_utils import caption_images
from transformers import AutoTokenizer
from llava.constants import DEFAULT_IMAGE_TOKEN

class CocoImageDataset(Dataset):
    def __init__(self, image_names: list[str], processor):
        super(CocoImageDataset, self).__init__()
        self.image_names = image_names
        self.processor = processor

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_path = os.path.join(args.image_dir_path, self.image_names[index])
        img = self.processor(Image.open(image_path).convert("RGB"))
        if args.device != "cpu":
            img = img.to(torch.float16).to(args.device)
        return img, self.image_names[index]


def process_single(batch, model, vis_processor,prompt: str, output_fd: TextIOWrapper):
    images, image_names = batch
    texts = [prompt] * len(image_names)
    results = [""] * len(image_names)
    for _ in range(args.infer_retry):
        with torch.no_grad():
            answers = generators[args.model](model, texts, images)
        for i, (name, answer) in enumerate(zip(image_names, answers, strict=True)):
            if answer.strip() and not results[i]:
                results[i] = name + " ### " + answer.replace("\r", " ").replace("\n", " ")
        if all(results):
            break
    if not all(results):
        raise ValueError("Missing caption after retries")
    output_fd.write("\n".join(results) + "\n")
    output_fd.flush()


def main():
    image_names = caption_images()
    model_load_path = getattr(args, f"{args.model}_ckpt_load_path")
    model, vis_processor = model_loaders[args.model](model_load_path, args.device, False, [])
    dataloader = DataLoader(
        CocoImageDataset(image_names, vis_processor),
        args.infer_bs_total,
        False,
        num_workers=args.infer_dataloader_worker,
    )
    
    prompt1  = "Please describe the image in great detail. Your response should have at least 100 words." 
    template = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. "
    "USER: <image>\n{prompt} ASSISTANT:"
)
    prompt_text = template.format(prompt=prompt1)
    os.makedirs(os.path.dirname(args.caption_eval_path) or ".", exist_ok=True)
    with open(args.caption_eval_path, "w" if args.restart else "x", encoding="utf-8") as f:

        for batch in tqdm(dataloader):
            process_single(batch, model, vis_processor,prompt_text, output_fd=f)


if __name__ == "__main__":
    main()
