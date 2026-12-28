from __future__ import annotations
import os, sys, torch
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from io import TextIOWrapper
from PIL import Image
import json
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from common.args import args
from common.models import model_loaders, generators


class QADataset(Dataset):
    def __init__(self, questions, processor):
        self.questions   = questions
        self.processor   = processor
        self.img_root    = args.image_dir_path

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        key, name, question = self.questions[idx]
        img_path = os.path.join(self.img_root, name)
        image = self.processor(Image.open(img_path).convert('RGB'))
        if args.device != 'cpu':
            image = image.to(torch.float16).to(args.device)
        return image, key, name, question

def process_single(batch, model, vis_processor, output_fd):
    images, ids, image_names, questions = batch
    template = (
        "Human: <image>\nHuman: According to the given image, only answer yes or no to the question faithfully: {}\nAI: "
    )
    prompted_questions = [template.format(q) for q in questions]

    bs = len(images)
    results = [""] * bs

    for _ in range(getattr(args, 'infer_retry', 3)):
        with torch.no_grad():
            answers = generators[args.model](model, prompted_questions, images)
        for i, (name, answer) in enumerate(zip(image_names, answers, strict=True)):
            if answer.strip() and not results[i]:
                clean_ans = answer.replace("\n", " ").strip()
                results[i] = json.dumps({
                    "question_id": int(ids[i]),
                    "image": name,
                    "question": questions[i],
                    "answer": clean_ans
                }, ensure_ascii=False)
        if all(results):
            break

    if not all(results):
        raise ValueError("Missing POPE response after retries")
    output_fd.write("\n".join(results) + "\n")


def main():
    path = f"dataset/pope/coco_pope_{args.pope_split}.json"
    output = os.path.join(args.pope_result_path, f"{args.pope_split}.jsonl")
    questions = []
    seen = set()
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["question_id"]
            if type(key) is not int or key in seen:
                raise ValueError(f"Invalid or repeated question ID {key!r}")
            seen.add(key)
            questions.append((key, item["image"], item["text"]))
    if not questions:
        raise ValueError("Empty POPE split")
    ckpt = getattr(args, f"{args.model}_ckpt_load_path")
    model, processor = model_loaders[args.model](ckpt, args.device, False, [])
    loader = DataLoader(QADataset(questions, processor), batch_size=args.infer_bs_total,
                        shuffle=False, num_workers=args.infer_dataloader_worker)
    os.makedirs(args.pope_result_path, exist_ok=True)
    with open(output, "w" if args.restart else "x", encoding="utf-8") as stream:
        for batch in tqdm(loader):
            process_single(batch, model, processor, stream)


if __name__ == "__main__":
    main()
