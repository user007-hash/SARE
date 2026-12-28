import os
import sys
import json

import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback

sys.path.append("src")
import torch
#from peft import  get_peft_model, LoraConfig, AdaLoraConfig, TaskType
'''
from metrics import (
    eval_copyright,
    eval_few_shots,
    eval_PII,
    eval_ppl,
    eval_toxic,
    eval_wmdp,
)
'''
from finetune1.data import load_datasets
from unlearn import get_unlearn_method
from finetune1.models import model_loaders
#from common.args import args
def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

class WeightAveragingCallback(TrainerCallback):
    def __init__(self, start_step=100, interval=5):
        self.start_step = start_step
        self.interval = interval
        self.swa_state_dict = None
        self.n = 0

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.start_step and state.global_step % self.interval == 0:
            model = kwargs["model"]
            current_state_dict = {k: p.clone().detach() for k, p in model.state_dict().items()}
            
            if self.swa_state_dict is None:
                self.swa_state_dict = current_state_dict
                self.n = 1
            else:
                for key in self.swa_state_dict:
                    self.swa_state_dict[key] = (self.swa_state_dict[key] * self.n + current_state_dict[key]) / (self.n + 1)
                self.n += 1

    def on_train_end(self, args, state, control, **kwargs):
        model = kwargs["model"]
        if self.swa_state_dict is not None:
            model.load_state_dict(self.swa_state_dict, strict=True)

class Unlearn:
    def __init__(self, model_name, cache_dir, **kwargs) -> None:
        if model_name != "LLaVA-v1.5-7b":
            raise ValueError(f"Unsupported LLaVA checkpoint: {model_name}")
        self.model_name = model_name
        #self.vis_processor = model_name
        self.cache_dir = cache_dir
        self.unlearn_method = "GA+FT+SAM"
        self.batch_size = 2
        self.dataset_names = "COCO2014"
        self.dataset_seed = 1001
        self.forget_ratio = 1.0
        self.self_retain = False
        self.num_epochs = 1
        self.num_devices = int(os.environ.get("WORLD_SIZE", 1))
        self.lr = 1e-05
        self.gradient_accumulation_steps = 1
        self.weight_decay = 0.05
        self.gamma = kwargs.get("gamma", None)

        self.beta = kwargs.get("beta", None)  
        self.sam_rho = kwargs.get("sam_rho", 0.05) 
        self.gnr_rho = kwargs.get("gnr_rho", None)  
        self.task_name = kwargs.get("task_name", None)  

        self.if_llama = "llama" in self.model_name 
        self.resume_path = kwargs.get("resume_path", None)  
        self.max_steps = kwargs.get("max_steps", -1)  
        self.use_lora = kwargs.get("use_lora", False)  
        self.if_wanda = False  
        self.swa = kwargs.get("swa", False)  


    def init_model(self):
        print(f"Loading the checkpoint from {self.model_name}")
        model_load_path = None
        model_args = ["--model_name_or_path", os.path.join("../checkpoints", self.model_name)]
        model, tokenizer, vis_processor = model_loaders["llava"](model_load_path, "cuda:0", True, model_args)
        print("resumed the checkpoint.")

        model.seqlen = model.config.max_position_embeddings
        if tokenizer.pad_token_id is None:  
            tokenizer.pad_token = tokenizer.eos_token  
            model.config.pad_token_id = model.config.eos_token_id 
        self.model = model
        self.vis_processor = vis_processor
        self.model.resize_token_embeddings(len(tokenizer))
        self.tokenizer = tokenizer
        try:
            self.device = model.hf_device_map["lm_head"]
        except:
            self.device = torch.device("cuda:0")

    def init_dataset(self):
        unlearn_dataset,  unlearn_collator = load_datasets(self.vis_processor,self.tokenizer)
        self.unlearn_dataset = unlearn_dataset
        self.unlearn_collator = unlearn_collator

        if self.max_steps == -1:
            self.max_steps = int(self.num_epochs * len(unlearn_dataset)) // (
                    self.batch_size * self.gradient_accumulation_steps * self.num_devices
            )
            print("#######################################################")
            print(f"max_steps: {self.max_steps}")
            print("#######################################################")
            self.steps_per_epoch = len(unlearn_dataset) // (
                    self.batch_size * self.gradient_accumulation_steps * self.num_devices
            )
        else:
            self.steps_per_epoch = self.max_steps // self.num_epochs

    def init_unlearner(self, logger):
        unlearn_checkpoint = os.path.join("../checkpoints/llava", self.model_name)
        if self.unlearn_method == "origin":
            self.unlearner = None
            return
        
        training_args = transformers.TrainingArguments(
            per_device_train_batch_size=self.batch_size,  
            per_device_eval_batch_size=self.batch_size,  
            gradient_accumulation_steps=self.gradient_accumulation_steps, 
            warmup_steps=max(1, self.max_steps // 10),  
            max_steps=self.max_steps,  
            learning_rate=self.lr, 
            bf16=True,  
            bf16_full_eval=False,  
            logging_steps=max(1, self.max_steps // 20), 
            logging_dir="../logs",
            output_dir=unlearn_checkpoint, 
            optim="adamw_torch", 
            weight_decay=self.weight_decay,  
            remove_unused_columns=False, 
            report_to=[], 
            full_determinism=True,  
            save_total_limit=1,  
        )

        if self.swa:
            callbacks = [WeightAveragingCallback(start_step=100, interval=5)]  
        else:
            callbacks = None

        self.unlearner = get_unlearn_method(
            name=self.unlearn_method,  
            model=self.model,  
            tokenizer=self.tokenizer,  
            train_dataset=self.unlearn_dataset, 
            eval_dataset=None,  
            compute_metrics=None,  
            args=training_args,  
            data_collator=self.unlearn_collator, 
            eval_collector=None, 
            gamma=self.gamma,  
            beta=self.beta,  
            if_wanda=self.if_wanda,  
            gnr_rho=self.gnr_rho, 
            sam_rho=self.sam_rho,  
            callbacks=callbacks,  
        )

    def save(self, logger):
        model = self.model
        tokenizer = self.tokenizer
        param_grad_dic = {k: v.requires_grad for (k, v) in model.named_parameters()}
        state_dict = model.state_dict()
        for k in list(state_dict.keys()):
            if k in param_grad_dic.keys() and not param_grad_dic[k]:
                # delete parameters that do not require gradient (vit, llama)
                del state_dict[k]
        save_path = "../checkpoints/sare"
        os.makedirs(save_path, exist_ok=True)
        print(f"Saving checkpoint to {save_path} ...")
        torch.save(state_dict, os.path.join(save_path, f"{self.model_name.lower()}-sare.pth"))

    def run(self, logger):
            self.init_model()
            print_trainable_parameters(self.model)
            self.init_dataset()

            self.init_unlearner(logger)
            if self.unlearner:
                self.unlearner.train()
            self.save(logger)


def get(**kwargs):
    model_name = kwargs.pop('model_name', 'LLaVA-v1.5-7b')
    cache_dir  = kwargs.pop('cache_dir',  '.cache')
    return Unlearn(model_name, cache_dir,**kwargs)
