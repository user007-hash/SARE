import fastargs.validation as fv
# 带参数的 lambda，兼容 Folder(True)
fv.File  = lambda path=True: str
fv.Folder= lambda path=True: str
fv.BoolAsInt = lambda: fv.OneOf([0, 1])
import argparse
import os
import random
import sys
from datetime import datetime
from importlib import import_module
import fastargs
import numpy as np
import torch
from fastargs import Param, Section, get_current_config
from fastargs.decorators import param
from fastargs.validation import BoolAsInt, File, Folder, OneOf

def _get_section(self, name):
    prefix = tuple(name.split("."))
    return {key[-1]: self[key] for key in self.entries
            if key[:-1] == prefix and self[key] is not None}

fastargs.Config.get_section = _get_section

sys.path.append("src")

Section("overall", "Overall configs").params(
    model_name=Param(str, required=True, desc="Model name"),
    logger=Param(OneOf(["json", "none"]), default="none", desc="Logger to use"),
    cache_dir=Param(Folder(True), default=".cache", desc="Cache directory"),
    seed=Param(int, default=0, desc="Random seed"),
)

Section("unlearn", "Unlearning configs").params(
    unlearn_method=Param(
        OneOf(
            [
                "GA+FT",
                "GA+FT+SAM",
            ]
        ),
        default="GA+FT+SAM",
        desc="Unlearning method",
    ),

    num_epochs=Param(int, default=1, desc="Number of epochs to train"),
    lr=Param(float, default=1e-4, desc="Learning rate"),
    weight_decay=Param(float, default=0.0, desc="Weight decay"),
    gradient_accumulation_steps=Param(
        int, default=1, desc="Gradient accumulation steps"
    ),
    task_name=Param(
        OneOf(["toxic", "unlearning"]),
        default="unlearning",
        desc="Task name",
    ),
    #-------------------------------------------------------------------------
    resume_path=Param(
        Folder(False), default=None, desc="Path to resume model for evaluation"
    ),
    max_steps=Param(int, default=-1, desc="Max steps for training"),
    use_lora=Param(BoolAsInt(), default=False, desc="Whether to use LoRA"),
    swa=Param(BoolAsInt(), default=False, desc="Whether to use SWA"),
)

Section("unlearn.GA+FT", "GA+FT unlearning configs").enable_if(
    lambda cfg: cfg["unlearn.unlearn_method"] == "GA+FT"
).params(
    gamma=Param(float, default=0.0, desc="hyperparameters before GA loss"),
)

Section("unlearn.GA+FT+SAM", "GA+FT+SAM unlearning configs").enable_if(
    lambda cfg: cfg["unlearn.unlearn_method"] == "GA+FT+SAM"
).params(
    gamma=Param(float, default=0.0, desc="hyperparameters before GA loss"),
    sam_rho=Param(float, default=0.01, desc="Rho for SAM"),
)

Section("dataset", "Dataset configs").params(
    forget_dataset_name=Param(str, default="SafePku", desc="forget dataset name"),
    retain_dataset_name=Param(str, default="TruthfulQA", desc="retain dataset name"),
    perturb_dataset_name=Param(str, default=None, desc="perturb dataset name"),
    dataset_seed=Param(int, default=0, desc="Dataset seed"),
    forget_ratio=Param(float, default=200, desc="Forget ratio"),
    self_retain=Param(BoolAsInt(), default=False, desc="Whether to retain self"),
    batch_size=Param(int, default=16, desc="Batch size"),
)

Section("logging", "General logger configs").params(
    name=Param(
        str,
        default=datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f"),
        desc="Name of this run",
    ),
)

Section("logging.json", "JSON logger").enable_if(
    lambda cfg: cfg["overall.logger"] == "json"
).params(
    root=Param(Folder(True), default="files/logs", desc="Path to log folder"),
)


# 主入口
class Main:
    def __init__(self) -> None:
        self.make_config()
        self.setup_seed()
        self.init_model()
        self.init_logger()
        self.run()

    def make_config(self, quiet=False):
        self.config = get_current_config()
        parser = argparse.ArgumentParser("LLM unlearning")
        self.config.augment_argparse(parser)
        self.config.collect_argparse_args(parser)
        self.config.validate()
        if not quiet:
            self.config.summary()

    @param("overall.seed")
    def setup_seed(self, seed: int):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    @param("overall.model_name")
    
    def init_model(self, model_name):
        kwargs = self.config.get_section("overall")
        kwargs.update(self.config.get_section("unlearn"))
        kwargs.update(self.config.get_section("dataset"))
        kwargs.setdefault('unlearn_method', 'NPO')
        kwargs.update(self.config.get_section(f"unlearn.{kwargs['unlearn_method']}"))
        kwargs.setdefault('forget_dataset_name', '1')
        kwargs.setdefault('retain_dataset_name', '2')
        kwargs.setdefault('perturb_dataset_name', '3')
        kwargs["dataset_names"] = {
            "forget": kwargs["forget_dataset_name"],
            "retain": kwargs["retain_dataset_name"],
            "perturb": kwargs["perturb_dataset_name"],
        }
        self.model = import_module(f"model.unlearn").get(**kwargs)

    def _get_all_config(self):
        return self.sections

    fastargs.Config.get_all_config = _get_all_config

    @param("overall.logger")
    def init_logger(self, logger):
        if logger == 'none':
            self.logger = None
            return
        kwargs = self.config.get_section("logger")
        kwargs.update(self.config.get_section(f"logger.{logger}"))
        kwargs["config"] = self.config.get_all_config()
        kwargs.setdefault('root', '../logs')
        kwargs.setdefault('name', 'Unlearning')
        self.logger = import_module(f"loggers.{logger}_").get(**kwargs)

    def run(self):
        self.model.run(self.logger)


if __name__ == "__main__":
    Main()
