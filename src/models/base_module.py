from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod
import inspect
import math
import torch
from lightning import LightningModule
from lightning.pytorch.utilities.rank_zero import rank_zero_warn
from lightning.pytorch.utilities.types import OptimizerLRScheduler


class BaseModule(LightningModule, ABC):

    def __init__(
        self,
        freeze: Optional[List[str]] = None,
        pretrained: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False, ignore=["criterion"])
        
        #
        self.freeze_params = freeze
        self.pretrained = pretrained
        self.load_ema = kwargs.get("load_ema", False)

    def on_train_start(self):
        """Called at the beginning of training after sanity check."""
        
    def on_train_end(self):
        """Called at the end of training before logger experiment is closed."""
    
    def on_validation_start(self):
        """Called at the beginning of validation."""

    def on_validation_end(self):
        """Called at the end of validation."""
    
    def on_test_start(self):
        """Called at the beginning of testing."""

    def on_test_end(self):
        """Called at the end of testing."""
    
    
    @abstractmethod
    def forward(self, x):
        pass
    
    @abstractmethod
    def model_step(self, batch):
        pass

    @abstractmethod
    def training_step(self, batch):
        pass

    @abstractmethod
    def validation_step(self, batch):
        pass
    
    @abstractmethod
    def test_step(self, batch):
        pass


    def on_train_epoch_end(self):
        """Called in the training loop at the very end of the epoch."""
        pass

    def on_validation_epoch_end(self):
        """Called in the validation loop at the very end of the epoch."""
        pass

    def on_test_epoch_end(self):
        """Called in the test loop at the very end of the epoch."""
        pass
    
    
    @staticmethod
    def _drop_criterion_buffers(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in state_dict.items() if not k.startswith("criterion.")}

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if "state_dict" in checkpoint:
            checkpoint["state_dict"] = self._drop_criterion_buffers(checkpoint["state_dict"])

        callbacks = checkpoint.get("callbacks", {})

        if not self.load_ema:
            has_ema = any(isinstance(state, dict) and state.get("average_model") is not None for state in callbacks.values())
            fitting = self._trainer is not None and self._trainer.state.fn == "fit"
            if has_ema and not fitting:
                rank_zero_warn(
                    "This checkpoint contains EMA weights, but the raw (non-averaged) weights are being loaded."
                )
            return
        
        ema_state_dict = None

        for callback_state in callbacks.values():
            average_model = callback_state.get("average_model")
            if average_model is not None:
                ema_state_dict = {
                    key.removeprefix("module.") if key.startswith("module.") else key: value
                    for key, value in average_model.items()
                    if key != "n_averaged"
                }
                break

        if ema_state_dict is None:
            self.print("No EMA weights found in checkpoint...")
            return
        
        ema_state_dict = self._drop_criterion_buffers(ema_state_dict)
        self.load_state_dict(ema_state_dict, strict=False)
        checkpoint["state_dict"] = ema_state_dict
        self.print("Loaded EMA weights from checkpoint...")
        
    def load_pretrained_weights(self, 
                                name_from: Optional[str], 
                                name_to: Optional[str], 
                                path: str,
                                state_dict_key: str = "state_dict",
                                blacklist: Optional[List[str]] = None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        if name_from is not None and name_to is not None:
            source = checkpoint[state_dict_key]
            count, partial, missing = 0, [], []
            # state_dict() covers parameters and persistent buffers (e.g. BatchNorm running statistics);
            # its tensors share memory with the module, so in-place copies update the model
            with torch.no_grad():
                for name, target in self.state_dict().items():
                    if name_to not in name:
                        continue
                    if blacklist is not None and any(bl_item in name for bl_item in blacklist):
                        continue
                    from_name = name.replace(name_to, name_from).strip('.')
                    if from_name not in source:
                        missing.append(name)
                        continue
                    src = source[from_name]
                    if src.shape == target.shape:
                        target.copy_(src)
                    else:
                        # shapes differ: copy the overlapping slice only
                        slices = tuple(slice(0, min(s, d)) for s, d in zip(src.shape, target.shape))
                        target[slices] = src[slices]
                        partial.append(f"{name}: {tuple(src.shape)} -> {tuple(target.shape)}")
                    count += 1
            self.print(f"Loaded {count} tensors from {path} with name mapping.")
            if partial:
                rank_zero_warn(f"{len(partial)} tensors only partially loaded from {path} (shape mismatch): {partial}")
            if missing:
                rank_zero_warn(f"{len(missing)} tensors matching '{name_to}' not found in {path}: {missing}")
        else:
            self.load_state_dict(checkpoint[state_dict_key], strict=False)
            self.print(f"Loaded weights from {path} without name mapping.")

    def setup(self, stage: str):
        if self.pretrained is not None and stage == "fit":
            for pretrained in self.pretrained:
                self.load_pretrained_weights(
                    pretrained.get("from", None), 
                    pretrained.get("to", None), 
                    pretrained["path"], 
                    state_dict_key=pretrained.get("state_dict_key", "state_dict"),
                    blacklist=pretrained.get("blacklist", None)
                )

        if self.freeze_params is not None:
            for freeze_param in self.freeze_params:
                for name, param in self.named_parameters():
                    if freeze_param in name:
                        param.requires_grad = False

    @property
    def total_steps(self) -> int:
        # number of optimizer steps of the whole fit: min(epoch-based count, trainer.max_steps)
        total_steps = self.trainer.estimated_stepping_batches
        if math.isinf(total_steps):
            raise ValueError("The LR schedule needs a finite horizon: set trainer.max_epochs or trainer.max_steps.")
        return int(total_steps)

    def build_optimizer(self) -> torch.optim.Optimizer:      
        
        if self.hparams["optimizer"].keywords.get("groups"):
            groups = []
            # assign model parameters to groups based on their names
            already_assigned_params = []
            for group_config in self.hparams["optimizer"].keywords["groups"]:
                group = {k: v for k, v in group_config.items() if k != "name"}
                model_named_params = {n: p for n, p in self.named_parameters() if (group_config["name"] in n) and (n not in already_assigned_params)}
                already_assigned_params.extend(model_named_params.keys())
                group["params"] = model_named_params.values()
                groups.append(group)
                
            # assign the rest of the model parameters to a default group
            remaining_params = [p for n, p in self.named_parameters() if n not in already_assigned_params]
            if remaining_params:
                groups.append({"params": remaining_params})
            
            optimizer_kwargs = self.hparams["optimizer"].keywords.copy()
            optimizer_kwargs.pop("groups", None)  # remove groups from the config
            return self.hparams["optimizer"].func(groups, **optimizer_kwargs)
        else:
            return self.hparams["optimizer"](self.named_parameters())

    def build_scheduler(self, optimizer):
        scheduler = None
        interval = "epoch"
            
        if self.hparams['scheduler'] is not None:

            def is_sequential_lr(scheduler) -> bool:
                return (
                    hasattr(scheduler, 'func') and
                    scheduler.func == torch.optim.lr_scheduler.SequentialLR
                )
                
            def is_one_cycle_lr(scheduler) -> bool:
                return (
                    hasattr(scheduler, 'func') and
                    scheduler.func == torch.optim.lr_scheduler.OneCycleLR
                )
                
            def is_polynomial_lr(scheduler) -> bool:
                return (
                    hasattr(scheduler, 'func') and
                    scheduler.func == torch.optim.lr_scheduler.PolynomialLR
                )
            
            # is sequential_lr
            if is_sequential_lr(self.hparams['scheduler']):
                scheduler_partials = list(self.hparams['scheduler'].keywords.get('schedulers', []))
                total_steps = self.total_steps

                # milestones: optimizer steps (int) or fractions of the whole fit (float in (0, 1))
                milestones = [
                    round(m * total_steps) if isinstance(m, float) else int(m)
                    for m in self.hparams['scheduler'].keywords.get('milestones', [])
                ]
                if len(milestones) != len(scheduler_partials) - 1:
                    raise ValueError(f"SequentialLR needs one milestone less than schedulers, got {len(milestones)} milestones and {len(scheduler_partials)} schedulers.")
                boundaries = [0, *milestones, total_steps]
                if any(end <= start for start, end in zip(boundaries[:-1], boundaries[1:])):
                    raise ValueError(f"SequentialLR milestones {milestones} must be increasing and lie within the {total_steps} training steps.")

                # each scheduler runs for its segment; its length is filled in unless the config sets it
                instantiated_schedulers = []
                for scheduler_partial, start, end in zip(scheduler_partials, boundaries[:-1], boundaries[1:]):
                    parameters = inspect.signature(scheduler_partial.func).parameters
                    length = {
                        arg: end - start for arg in ("total_steps", "total_iters", "T_max")
                        if arg in parameters and arg not in scheduler_partial.keywords
                    }
                    instantiated_schedulers.append(scheduler_partial(optimizer=optimizer, **length))

                scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=instantiated_schedulers, milestones=milestones)
                interval = "step"

            # is not sequential_lr
            else:
                if is_one_cycle_lr(self.hparams['scheduler']):
                    scheduler = self.hparams['scheduler'](optimizer=optimizer, total_steps=self.total_steps)
                    interval = "step"
                elif is_polynomial_lr(self.hparams['scheduler']):
                    scheduler = torch.optim.lr_scheduler.PolynomialLR(
                        optimizer=optimizer,
                        total_iters=self.total_steps,
                        power=self.hparams['scheduler'].keywords.get("power", 1.0)
                    )
                    interval = "step"
                else:
                    scheduler = self.hparams['scheduler'](optimizer=optimizer)

        return scheduler, interval
    
    def configure_optimizers(self):
        optimizer = self.build_optimizer()
        scheduler, interval = self.build_scheduler(optimizer)

        optimizers_dict: OptimizerLRScheduler = {"optimizer": optimizer}
        
        if scheduler is not None:
            optimizers_dict["lr_scheduler"] = {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": interval,
                "frequency": 1,
            }

        return optimizers_dict