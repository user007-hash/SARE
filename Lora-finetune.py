import json, os, torch, random
from PIL import Image
from transformers import TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX
from create_data import PosNegData
IMAGE_DIR = "dataset/images"
OUTPUT_DIR = "checkpoints/peft-efuf-lora1"
# ---------------------------------------------------

TXT_MAX = 2048      
DEVICE = "cuda"
BATCH_SZ = 4
GRAD_ACC = 4
EPOCHS = 4
LR = 2e-4
SAVE_STEPS = 500        

disable_torch_init()
model_path = "checkpoints/llava-v1.5-7b"
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, _ = load_pretrained_model(
    model_path, None, model_name, load_8bit=False, load_4bit=False,
    device_map="auto"
)

efuf_ckpt = "checkpoints/llava-efuf-7b.pth"
if os.path.exists(efuf_ckpt):
    ckpt = torch.load(efuf_ckpt, map_location="cpu")
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    print("✅ EFUF 权重已加载")

model.resize_token_embeddings(len(tokenizer))

# 3. LoRA
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4, lora_alpha=16,
    target_modules=["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none",
)
model = get_peft_model(model, lora_cfg)
for n, p in model.named_parameters():
    if "vision_tower" in n:
        p.requires_grad = False
model.print_trainable_parameters()

# 4. Dataset
train_dataset = PosNegData(image_processor,tokenizer)

def data_collator(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "images": torch.stack([b["image"] for b in batch]),
    }

# 5. Trainer
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SZ,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    logging_steps=1,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=2,
    optim="adamw_torch",
    remove_unused_columns=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()

# 6. 保存合并后的 adapter
model = model.merge_and_unload()
save_path = os.path.join(OUTPUT_DIR, "llava-lora-merged1_correct_prompt.pth")
torch.save({"model": model.state_dict()}, save_path)
print("✅ 训练完成，合并权重已保存至", save_path)
