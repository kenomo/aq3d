import itertools
from typing import Any, Dict, Optional, Union
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback
from torch.optim.swa_utils import AveragedModel, get_ema_avg_fn


class EMAWeightAveraging(Callback):
    """EMA of model weights, swapped in for validation and at the end of training."""

    def __init__(
        self,
        decay: float = 0.9999,
        use_buffers: bool = True,
        update_every_n_steps: int = 1,
        update_starting_at_step: int = 0,
        device: Optional[Union[torch.device, str, int]] = None,
    ) -> None:
        super().__init__()
        self.decay = decay
        self.use_buffers = use_buffers
        self.update_every_n_steps = update_every_n_steps
        self.update_starting_at_step = update_starting_at_step
        self.device = torch.device(device) if isinstance(device, str) else device

        self._average_model: Optional[AveragedModel] = None
        self._swapped: Optional[list[torch.Tensor]] = None


    # Lifecycle
    def setup(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage: str) -> None:
        if stage == "fit" and self._average_model is None:
            self._average_model = AveragedModel(
                model=pl_module,
                device=self.device,
                avg_fn=get_ema_avg_fn(decay=self.decay),
                use_buffers=self.use_buffers,
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        # global_step counts optimizer steps, so this is accumulation-safe.
        step = trainer.global_step
        if step < self.update_starting_at_step:
            return
        if step % self.update_every_n_steps == 0:
            self._average_model.update_parameters(pl_module)

    # Swap EMA weights in for eval
    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        if trainer.sanity_checking or self._average_model is None:
            return
        if int(self._average_model.n_averaged) == 0:
            return  # nothing accumulated yet; leave live weights alone
        self._swap_in(pl_module)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        self._swap_out(pl_module)

    # Checkpointing
    def state_dict(self) -> Dict[str, Any]:
        if self._average_model is None:
            return {}
        return {
            "average_model": self._average_model.state_dict(),
            "decay": self.decay,
            "use_buffers": self.use_buffers,
            "update_every_n_steps": self.update_every_n_steps,
            "update_starting_at_step": self.update_starting_at_step,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._pending_state = state_dict
        
    def on_fit_start(self, trainer, pl_module) -> None:
        pending = getattr(self, "_pending_state", None)
        if pending is None or self._average_model is None:
            return
        if "average_model" in pending:
            average_state = {k: v for k, v in pending["average_model"].items() if not k.startswith("module.criterion.")}
            self._average_model.load_state_dict(average_state)
        self._pending_state = None

    def _tensors(self, module: torch.nn.Module):
        return itertools.chain(module.parameters(), module.buffers())

    def _swap_in(self, pl_module: "pl.LightningModule") -> None:
        self._swapped = [t.detach().clone() for t in self._tensors(pl_module)]
        for avg, cur in zip(self._tensors(self._average_model.module), self._tensors(pl_module)):
            cur.data.copy_(avg.data.to(cur.device))

    def _swap_out(self, pl_module: "pl.LightningModule") -> None:
        if self._swapped is None:
            return
        for saved, cur in zip(self._swapped, self._tensors(pl_module)):
            cur.data.copy_(saved)
        self._swapped = None