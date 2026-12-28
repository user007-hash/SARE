from __future__ import annotations
import torch, math
from torch.cuda.amp import autocast  # type: ignore
from common.utils import to_device
from common.args import args
from common.models import model_forward, batch_collators


class WeightScheduler:
    def __init__(
        self,
        start_weight: float,   
        end_weight: float,     
        total_step: int,       
        start_step_pos=0.0,    
        end_step_pos=1.0,      
        type="linear",
    ):
        start_step, end_step = total_step * start_step_pos, total_step * end_step_pos
        self.start_step = start_step
        self.end_step = end_step
        self.start_weight = start_weight
        self.end_weight = end_weight
        if type == "linear":
            self.step_fn = lambda step: (step - start_step) / (end_step - start_step)
        elif type == "exp":
            self.step_fn = lambda step: 1 - math.exp(-(step - start_step) / (end_step - start_step))
        elif type == "const":
            assert start_weight == end_weight
            self.step_fn = lambda step: 0
        else:
            raise NotImplementedError()

    def at_step(self, step: int) -> float:
        if step < self.start_step:
            return self.start_weight
        elif step > self.end_step:
            return self.end_weight
        else:
            return self.start_weight + (self.end_weight - self.start_weight) * self.step_fn(step)


def batch_forward(model, end_sym: list[bool], inputs: list, inputs_mask: list[bool], reduction="mean"):
    # batch size for different types of input
    bs_all = [input["image"].shape[0] for input in inputs]

    # filter out  zero-weighted components to save VRAM
    end_sym = [e for e, m in zip(end_sym, inputs_mask) if m]
    inputs = [t for t, m in zip(inputs, inputs_mask) if m]
    bs = [t for t, m in zip(bs_all, inputs_mask) if m]

    end_sym_per_sample = []
    for b, e in zip(bs, end_sym):
        end_sym_per_sample.extend([e] * b)

    model_inputs = batch_collators[args.model](*inputs)
    assert model_inputs["image"].shape[0] == len(end_sym_per_sample)
    with autocast(dtype=args.train_dtype):
        loss = model_forward[args.model](model, model_inputs, end_sym_per_sample)
    losses = list(torch.split(loss, bs))

    # expand back to match input params
    for i, (bs, mask) in enumerate(zip(bs_all, inputs_mask)):
        if not mask:
            losses.insert(i, torch.zeros(bs, device=loss.device, dtype=loss.dtype))

    if reduction == "none":
        return losses
    if reduction == "mean":
        return tuple(l.mean() for l in losses)
    raise ValueError(f"Unsupported reduction: {reduction}")


def get_loss(
    model: torch.nn.Module,
    pos: dict,
    sent: dict,
    neg: dict,
    step: int,
    pos_w_scheduler: WeightScheduler,
    neg_w_scheduler: WeightScheduler,
):
    pos, sent, neg = to_device([pos, sent, neg], args.device, args.train_dtype)  # type: ignore
    max_score = args.hal_clip_thres + args.norm_clip_thres
    pos_w = pos_w_scheduler.at_step(step)
    neg_w = neg_w_scheduler.at_step(step)

    loss_pos, loss_sent, loss_neg = batch_forward(
        model,
        [False, True, False],
        [pos, sent, neg],
        [pos_w > 0, args.sent_w > 0, neg_w > 0],
        reduction="none",
    )
    loss_pos_weighted = (loss_pos * pos["score"]).mean() * pos_w
    loss_neg_weighted = (loss_neg * (max_score - neg["score"])).mean() * neg_w
    loss_sent_weighted = (loss_sent * sent["score"]).mean() * args.sent_w

    loss = loss_pos_weighted  + loss_sent_weighted - loss_neg_weighted
    return loss, loss_pos.mean(),  loss_sent.mean(), loss_neg.mean()


def main():
    pass


if __name__ == "__main__":
    main()
