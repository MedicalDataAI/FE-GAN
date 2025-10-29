from torch.optim.lr_scheduler import _LRScheduler
class LinearDecayLR(_LRScheduler):
    def __init__(self, optimizer, start_epoch, total_epochs, last_epoch=-1):
        self.start_epoch = start_epoch
        self.total_epochs = total_epochs
        super(LinearDecayLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.start_epoch:
            return [base_lr for base_lr in self.base_lrs]
        else:
            return [base_lr * (1 - (self.last_epoch - self.start_epoch) / (self.total_epochs - self.start_epoch)) for base_lr in self.base_lrs]