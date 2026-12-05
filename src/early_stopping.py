import copy


class EarlyStopping:
    """
    Decides when to stop training and remembers the best weights.

    It never touches data: the training loop computes the validation loss after each
    epoch and passes it to step(). Create a new instance for every fit, because it
    keeps state (best loss, epochs without improvement).

    Usage in a training loop:
        for epoch in range(epochs):
            ...train one epoch, compute val_loss...
            if early_stopping.step(epoch, val_loss, model):
                break
        early_stopping.restore(model)
    """

    def __init__(self, patience=10, on_epoch=None):
        """
        Args:
            patience (int): epochs without a lower validation loss before stopping.
            on_epoch (callable, optional): called as on_epoch(epoch, val_loss) after each
                epoch, e.g. to report to Optuna and raise optuna.TrialPruned.
        """
        if patience < 1:
            raise ValueError(f"EarlyStopping: patience must be at least 1, got {patience}")
        self.patience = patience
        self.on_epoch = on_epoch
        self.best_loss = float('inf')
        self.best_epoch = None
        self.best_state = None
        self.wait = 0

    def step(self, epoch, val_loss, model):
        """Record this epoch's validation loss; return True when training should stop."""
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch, self.wait = val_loss, epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.wait += 1

        if self.on_epoch is not None:
            self.on_epoch(epoch, val_loss)

        stop = self.wait >= self.patience
        if stop:
            print(f"early stop: no improvement for {self.patience} epochs, "
                  f"best epoch {self.best_epoch} (validation loss {self.best_loss:.4f})")
        return stop

    def restore(self, model):
        """Load the weights of the best epoch into model (no-op if step() was never called)."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
