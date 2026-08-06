import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from dataset import UnLearningData, UnLearningDataWithLabel
import numpy as np
from utils import *


def fit_one_unlearning_cycle(epochs, model, train_loader, val_loader, lr, device):
    history = []

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        train_losses = []
        lrs = []
        for batch in train_loader:
            loss = training_step(model, batch, device)
            loss.backward()
            train_losses.append(loss.detach().cpu())

            optimizer.step()
            optimizer.zero_grad()

            lrs.append(get_lr(optimizer))

        result = evaluate(model, val_loader, device)
        result["train_loss"] = torch.stack(train_losses).mean()
        result["lrs"] = lrs
        epoch_end(model, epoch, result)
        history.append(result)
    return history


def UnlearnerLoss(output, labels, full_teacher_logits, unlearn_teacher_logits, KL_temperature):
    """Bad-teacher (blindspot) distillation loss.

    Reference: "Can Bad Teaching Induce Forgetting? Unlearning in Deep Networks
    Using an Incompetent Teacher" (AAAI 2023).

    Each sample carries a binary label from ``UnLearningData``:
        labels == 1  -> forget sample  -> imitate the *incompetent* teacher
        labels == 0  -> retain sample  -> imitate the *fully-trained* teacher

    The student is pushed (via temperature-scaled KL divergence) towards the
    per-sample selected teacher, so it keeps its knowledge on retain data while
    collapsing to a near-random response on forget data.
    """
    labels = torch.unsqueeze(labels, dim=1)

    f_teacher_out = F.softmax(full_teacher_logits / KL_temperature, dim=1)
    u_teacher_out = F.softmax(unlearn_teacher_logits / KL_temperature, dim=1)

    # For each sample pick the teacher distribution to mimic.
    overall_teacher_out = labels * u_teacher_out + (1 - labels) * f_teacher_out

    student_out = F.log_softmax(output / KL_temperature, dim=1)
    return F.kl_div(student_out, overall_teacher_out, reduction="batchmean")


def blindspot_unlearner(
    model,
    unlearning_teacher,
    full_trained_teacher,
    retain_data,
    forget_data,
    epochs=10,
    optimizer="adam",
    lr=0.01,
    batch_size=256,
    num_workers=0,
    device="cuda",
    KL_temperature=1,
):
    # creating the unlearning dataset.
    unlearning_data = UnLearningData(forget_data=forget_data, retain_data=retain_data)
    unlearning_loader = DataLoader(
        unlearning_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device == "cuda")
    )

    unlearning_teacher.eval()
    full_trained_teacher.eval()
    if optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        # if optimizer is not a valid string, then assuming it as a function to return optimizer
        optimizer = optimizer  # (model.parameters())

    for epoch in range(epochs):
        # =============================== todo ===============================
        model.train()
        running_loss, num_samples = 0.0, 0

        for x, y in unlearning_loader:
            x = x.to(device)
            y = y.float().to(device)

            # Both teachers are frozen: only produce reference distributions.
            with torch.no_grad():
                full_teacher_logits = full_trained_teacher(x)
                unlearn_teacher_logits = unlearning_teacher(x)

            output = model(x)
            optimizer.zero_grad()
            loss = UnlearnerLoss(
                output=output,
                labels=y,
                full_teacher_logits=full_teacher_logits,
                unlearn_teacher_logits=unlearn_teacher_logits,
                KL_temperature=KL_temperature,
            )
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            num_samples += x.size(0)

        loss = running_loss / max(num_samples, 1)
        # =============================== end todo ===============================
        print("Epoch {} Unlearning Loss {}".format(epoch + 1, loss))


def blindspot_unlearner_retain_aware(
    model,
    unlearning_teacher,
    full_trained_teacher,
    retain_data,
    forget_data,
    epochs=10,
    lr=0.01,
    batch_size=256,
    num_workers=0,
    device="cuda",
    KL_temperature=1,
    retain_ce_weight=1.0,
):
    """Improved unlearner (our method): Retain-Aware Bad Teacher.

    Pure bad-teacher distillation only *imitates* the competent teacher on
    retain data; when the forget class is entangled with retain classes the
    distillation signal is noisy and retain accuracy drops. We add a supervised
    cross-entropy term on retain samples (using their ground-truth labels),
    weighted by ``retain_ce_weight``, which anchors the student's decision
    boundary on the data we want to keep and improves the forget/retain
    trade-off at negligible extra cost.

    Total loss = KL_distillation + retain_ce_weight * CE(retain, y_true)
    """
    unlearning_data = UnLearningDataWithLabel(forget_data=forget_data, retain_data=retain_data)
    unlearning_loader = DataLoader(
        unlearning_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device == "cuda")
    )

    unlearning_teacher.eval()
    full_trained_teacher.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        running_loss, num_samples = 0.0, 0

        for x, y, clabel in unlearning_loader:
            x = x.to(device)
            y = y.float().to(device)
            clabel = clabel.to(device)

            with torch.no_grad():
                full_teacher_logits = full_trained_teacher(x)
                unlearn_teacher_logits = unlearning_teacher(x)

            output = model(x)

            kd_loss = UnlearnerLoss(
                output=output,
                labels=y,
                full_teacher_logits=full_teacher_logits,
                unlearn_teacher_logits=unlearn_teacher_logits,
                KL_temperature=KL_temperature,
            )

            # Supervised anchor on retain samples only (labels == 0).
            retain_mask = y == 0
            if retain_mask.any():
                ce_loss = F.cross_entropy(output[retain_mask], clabel[retain_mask])
            else:
                ce_loss = torch.zeros((), device=device)

            loss = kd_loss + retain_ce_weight * ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            num_samples += x.size(0)

        print(
            "Epoch {} Retain-Aware Unlearning Loss {}".format(epoch + 1, running_loss / max(num_samples, 1))
        )


def _flatten_grads(grads, params):
    """Flatten a possibly sparse/partial autograd result into one vector."""
    chunks = []
    for grad, param in zip(grads, params):
        if grad is None:
            chunks.append(torch.zeros_like(param).reshape(-1))
        else:
            chunks.append(grad.detach().reshape(-1))
    return torch.cat(chunks)


def _assign_flat_grads(params, flat_grad):
    """Assign a flattened gradient vector back to model parameters."""
    offset = 0
    for param in params:
        size = param.numel()
        param.grad = flat_grad[offset : offset + size].view_as(param).clone()
        offset += size


def entanglement_aware_unlearner(
    model,
    unlearning_teacher,
    full_trained_teacher,
    retain_data,
    forget_data,
    epochs=1,
    lr=0.0001,
    batch_size=256,
    num_workers=0,
    device="cuda",
    KL_temperature=1,
    retain_ce_weight=1.0,
):
    """Unlearn with retain/forget gradient conflict projection.

    The standard retain-aware Bad Teacher combines two objectives with a
    scalar coefficient. This variant keeps the same teacher objectives but
    computes their gradients separately. When the forget gradient conflicts
    with the related-retain gradient, the conflicting component is removed
    before the update. Each objective is then normalized so the update is
    controlled by direction rather than a hand-tuned global loss scale.

    ``retain_data`` should contain retain samples selected by feature
    similarity to the forget set. Forget batches are replayed to match the
    number of retain batches, making the projected update present throughout
    an unlearning epoch.
    """
    if len(retain_data) == 0 or len(forget_data) == 0:
        raise ValueError("retain_data and forget_data must both be non-empty")

    retain_loader = DataLoader(
        retain_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    forget_loader = DataLoader(
        forget_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    unlearning_teacher.eval()
    full_trained_teacher.eval()

    for epoch in range(epochs):
        model.train()
        retain_iter = iter(retain_loader)
        forget_iter = iter(forget_loader)
        num_steps = max(len(retain_loader), len(forget_loader))
        running_loss = 0.0

        for _ in range(num_steps):
            try:
                retain_batch = next(retain_iter)
            except StopIteration:
                retain_iter = iter(retain_loader)
                retain_batch = next(retain_iter)
            try:
                forget_batch = next(forget_iter)
            except StopIteration:
                forget_iter = iter(forget_loader)
                forget_batch = next(forget_iter)

            retain_x = retain_batch[0].to(device)
            retain_clabel = retain_batch[2].long().to(device)
            forget_x = forget_batch[0].to(device)

            with torch.no_grad():
                retain_teacher_logits = full_trained_teacher(retain_x)
                forget_teacher_logits = unlearning_teacher(forget_x)
                forget_full_teacher_logits = full_trained_teacher(forget_x)

            retain_output = model(retain_x)
            retain_flags = torch.zeros(retain_output.size(0), device=device)
            retain_kd = UnlearnerLoss(
                output=retain_output,
                labels=retain_flags,
                full_teacher_logits=retain_teacher_logits,
                unlearn_teacher_logits=retain_teacher_logits,
                KL_temperature=KL_temperature,
            )
            retain_ce = F.cross_entropy(retain_output, retain_clabel)
            retain_loss = retain_kd + retain_ce_weight * retain_ce
            retain_grads = torch.autograd.grad(retain_loss, params, allow_unused=True)

            forget_output = model(forget_x)
            forget_flags = torch.ones(forget_output.size(0), device=device)
            forget_loss = UnlearnerLoss(
                output=forget_output,
                labels=forget_flags,
                full_teacher_logits=forget_full_teacher_logits,
                unlearn_teacher_logits=forget_teacher_logits,
                KL_temperature=KL_temperature,
            )
            forget_grads = torch.autograd.grad(forget_loss, params, allow_unused=True)

            retain_vector = _flatten_grads(retain_grads, params)
            forget_vector = _flatten_grads(forget_grads, params)
            retain_norm = retain_vector.norm().clamp_min(1e-12)

            dot = torch.dot(forget_vector, retain_vector)
            if dot < 0:
                forget_vector = forget_vector - (dot / retain_norm.square()) * retain_vector

            # Normalize both objectives so no fixed lambda is required to
            # compensate for their different raw loss scales.
            forget_vector = forget_vector / forget_vector.norm().clamp_min(1e-12)
            retain_vector = retain_vector / retain_norm
            combined_vector = forget_vector + retain_vector

            optimizer.zero_grad(set_to_none=True)
            _assign_flat_grads(params, combined_vector)
            optimizer.step()
            running_loss += retain_loss.detach().item() + forget_loss.detach().item()

        print(
            "Epoch {} Entanglement-Aware Unlearning Loss {} (steps={})".format(
                epoch + 1, running_loss / max(num_steps, 1), num_steps
            )
        )
