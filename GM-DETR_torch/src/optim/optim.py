
import torch 
import torch.nn as nn 
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import _LRScheduler
from bisect import bisect_right

from src.core import register


__all__ = ['AdamW', 'SGD', 'Adam', 'MultiStepLR', 'CosineAnnealingLR', 'OneCycleLR', 'LambdaLR', 'WarmupMultiStepLR']



SGD = register(optim.SGD)
Adam = register(optim.Adam)
AdamW = register(optim.AdamW)


MultiStepLR = register(lr_scheduler.MultiStepLR)
CosineAnnealingLR = register(lr_scheduler.CosineAnnealingLR)
OneCycleLR = register(lr_scheduler.OneCycleLR)
LambdaLR = register(lr_scheduler.LambdaLR)


@register
class WarmupMultiStepLR(_LRScheduler):
	def __init__(self, optimizer, milestones, gamma=0.1, warmup_steps=0, warmup_start_factor=0.001, last_epoch=-1):
		if not list(milestones) == sorted(milestones):
			raise ValueError(f'Milestones should be increasing integers. Got {milestones}')
		self.milestones = milestones
		self.gamma = gamma
		self.warmup_steps = max(0, int(warmup_steps))
		self.warmup_start_factor = warmup_start_factor
		self._warmup_step = 0
		super().__init__(optimizer, last_epoch)
		if self.warmup_steps > 0:
			self._set_lr(self.warmup_start_factor)

	def _set_lr(self, factor):
		for base_lr, param_group in zip(self.base_lrs, self.optimizer.param_groups):
			param_group['lr'] = base_lr * factor

	def step_update(self):
		if self.warmup_steps == 0 or self._warmup_step >= self.warmup_steps:
			return
		self._warmup_step += 1
		alpha = self._warmup_step / self.warmup_steps
		factor = self.warmup_start_factor + alpha * (1.0 - self.warmup_start_factor)
		self._set_lr(factor)

	def get_lr(self):
		epoch = self.last_epoch
		return [base_lr * (self.gamma ** bisect_right(self.milestones, epoch)) for base_lr in self.base_lrs]
