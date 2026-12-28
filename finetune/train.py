from __future__ import annotations

import json
import os
import sys

import torch
import wandb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from common.args import args
from common.utils import Logger, create_placeholder

os.environ["WANDB_MODE"] = "offline"
os.environ["http_proxy"] = os.environ["https_proxy"] = args.proxy
os.environ["WANDB__SERVICE_WAIT"] = "300"

from time import time

from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.models import model_loaders
from finetune.data import load_datasets
from finetune.loss import WeightScheduler, get_loss


def train_step(
    model: torch.nn.Module,
    pos,
    sent,
    neg,
    step: int,
    epoch: int,
    pos_w_scheduler: WeightScheduler,
    neg_w_scheduler: WeightScheduler,
    optimizer: AdamW,
):
    optimizer.zero_grad()
    loss, loss_pos, loss_sent, loss_neg = get_loss(
        model, pos, sent, neg, step, pos_w_scheduler, neg_w_scheduler
    )
    if step % args.print_per_n_step == 0:
        tqdm.write(
            f"epoch: {epoch+1}, step: {step+1}, loss_pos: {loss_pos.item()}, "
            f"loss_sent: {loss_sent.item()}, loss_neg: {loss_neg.item()}, loss: {loss.item()}"
        )
    loss.backward()
    optimizer.step()

def train(
    model: torch.nn.Module,
    train_loader_pos: DataLoader[dict],
    train_loader_sent: DataLoader[dict],
    train_loader_neg: DataLoader[dict],
    valid_loader_pos: DataLoader[dict],
    valid_loader_sent: DataLoader[dict],
    valid_loader_neg: DataLoader[dict],
    optimizer: AdamW,
):
    # model.train()
    num_step = len(train_loader_neg)
    eval_per_n_step = num_step // args.eval_per_epoch + 1
    pos_w_scheduler = WeightScheduler(
        args.pos_w_start, args.pos_w_end, num_step, args.pos_w_start_step_pos, type=args.pos_w_sched_type
    )
    neg_w_scheduler = WeightScheduler(
        args.neg_w_start, args.neg_w_end, num_step, args.neg_w_start_step_pos, type=args.neg_w_sched_type
    )
    for epoch in range(args.train_epoch):
        print(f"Epoch {epoch+1}:")
        for batch_idx, (pos, sent, neg) in tqdm(
            enumerate(zip(train_loader_pos, train_loader_sent, train_loader_neg)), total=num_step
        ):
            step = epoch * num_step + batch_idx
            try:
                train_step(
                    model, pos, sent, neg, step, epoch, pos_w_scheduler, neg_w_scheduler, optimizer
                )
            except RuntimeError as e:
                if "out of memory" in str(e) and args.skip_oom_batch:
                    tqdm.write(f"Skipping batch {batch_idx} due to OOM error.")
                    # Free up memory
                    del pos, sent, neg
                    torch.cuda.empty_cache()
                else:
                    raise e


def main():

    model_load_path = None
    model_args = []
    model, vis_processor = model_loaders[args.model](model_load_path, args.device, True, model_args)
    print("resumed the checkpoint.")

    train_pos, valid_pos = load_datasets(vis_processor, args.train_bs_pos, args.infer_bs_pos, type=1, continuous=True)
    train_sent, valid_sent = load_datasets(
        vis_processor, args.train_bs_sent, args.infer_bs_sent, "sentence", continuous=True
    )
    train_neg, valid_neg = load_datasets(vis_processor, args.train_bs_neg, args.infer_bs_neg, type=-1, continuous=False)
    print("Datasets loaded.")

    optim = AdamW(model.parameters(), lr=args.train_lr, weight_decay=args.train_wd)

    train(model, train_pos,  train_sent, train_neg, valid_pos,  valid_sent, valid_neg, optim)
    param_grad_dic = {k: v.requires_grad for (k, v) in model.named_parameters()}
    state_dict = model.state_dict()
    for k in list(state_dict.keys()):
        if k in param_grad_dic.keys() and not param_grad_dic[k]:
            # delete parameters that do not require gradient (vit, llama)
            del state_dict[k]

    save_path = "checkpoints/Owl-EFUF"
    os.makedirs(save_path, exist_ok=True)
    print(f"Saving checkpoint to {save_path} ...")
    torch.save(state_dict, os.path.join(save_path, "model.pth"))



if __name__ == "__main__":
    main()
