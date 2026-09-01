from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod
import torch
from lightning import LightningModule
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
    
    
    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if not self.load_ema:
            return
        
        callbacks = checkpoint.get("callbacks", {})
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
        
        self.load_state_dict(ema_state_dict, strict=False)
        checkpoint["state_dict"] = ema_state_dict
        self.print("Loaded EMA weights from checkpoint...")
        
    def load_pretrained_weights(self, name_from: Optional[str], name_to: Optional[str], path: str, state_dict_key: str = "state_dict"):
        checkpoint = torch.load(path, weights_only=False)

        if name_from is not None and name_to is not None:
            count = 0
            for name, param in self.named_parameters():
                if name_to in name:
                    from_name = name.replace(name_to, name_from)
                    from_name = from_name.strip('.')
                    if from_name in checkpoint[state_dict_key]:
                        if param.shape == checkpoint[state_dict_key][from_name].shape:
                            param.data.copy_(checkpoint[state_dict_key][from_name].data)
                            count += 1
                        else:
                            src = checkpoint[state_dict_key][from_name].data
                            slices = tuple(slice(0, min(s, d)) for s, d in zip(src.shape, param.data.shape))
                            param.data[slices] = src[slices]
                            count += 1
            self.print(f"Loaded {count} weights from {path} with name mapping.")
        else:
            self.load_state_dict(checkpoint[state_dict_key], strict=False)
            self.print(f"Loaded weights from {path} without name mapping.")

    def setup(self, stage: str):
        if self.pretrained is not None:
            for pretrained in self.pretrained:
                self.load_pretrained_weights(
                    pretrained.get("from", None), 
                    pretrained.get("to", None), 
                    pretrained["path"], 
                    state_dict_key=pretrained.get("state_dict_key", "state_dict")
                )

        if self.freeze_params is not None:
            for freeze_param in self.freeze_params:
                for name, param in self.named_parameters():
                    if freeze_param in name:
                        param.requires_grad = False

    @property
    def steps_per_epoch(self) -> int:
        """Get the number of steps per epoch dynamically."""
        grad_accumulation = 1
        if hasattr(self.trainer, 'accumulate_grad_batches') and self.trainer is not None:
            grad_accumulation = self.trainer.accumulate_grad_batches

        if hasattr(self.trainer, 'datamodule') and self.trainer.datamodule is not None:
            return len(self.trainer.datamodule.train_dataloader()) // grad_accumulation
        elif hasattr(self.trainer, 'train_dataloader') and self.trainer.train_dataloader is not None:
            return len(self.trainer.train_dataloader) // grad_accumulation
        else:
            # fallback
            return self.trainer.limit_train_batches or 1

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
                scheduler_partials = self.hparams['scheduler'].keywords.get('schedulers', [])
                milestones = self.hparams['scheduler'].keywords.get('milestones', [])
                
                # Instantiate each scheduler with the optimizer
                instantiated_schedulers = []
                for scheduler_partial, milestone in zip(scheduler_partials, milestones):
                    if is_one_cycle_lr(scheduler_partial):
                        instantiated_scheduler = scheduler_partial(optimizer=optimizer, steps_per_epoch=self.steps_per_epoch)
                        interval = "step"
                    elif is_polynomial_lr(scheduler_partial):
                        instantiated_scheduler = scheduler_partial(optimizer=optimizer, total_iters=self.steps_per_epoch * milestone)
                        interval = "step"
                    else:
                        instantiated_scheduler = scheduler_partial(optimizer=optimizer)
                    instantiated_schedulers.append(instantiated_scheduler)
                
                # Create the SequentialLR with instantiated schedulers
                scheduler = self.hparams['scheduler'](optimizer=optimizer, schedulers=instantiated_schedulers, milestones=milestones)

            # is not sequential_lr
            else:
                if is_one_cycle_lr(self.hparams['scheduler']):
                    scheduler = self.hparams['scheduler'](optimizer=optimizer, steps_per_epoch=self.steps_per_epoch)
                    interval = "step"
                elif is_polynomial_lr(self.hparams['scheduler']):
                    scheduler = torch.optim.lr_scheduler.PolynomialLR(
                        optimizer=optimizer, 
                        total_iters=self.steps_per_epoch * self.hparams['scheduler'].keywords.get("epochs"),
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