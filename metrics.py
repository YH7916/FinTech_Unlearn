from torch.nn import functional as F
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def JSDiv(p, q):
    m = (p + q) / 2
    return 0.5 * F.kl_div(torch.log(p), m) + 0.5 * F.kl_div(torch.log(q), m)


def entropy(p, dim=-1, keepdim=False):
    return -torch.where(p > 0, p * p.log(), p.new([0.0])).sum(dim=dim, keepdim=keepdim)


# --------------------------------------------------------------------------- #
# Metric 1: Membership Inference Attack (MIA)
# --------------------------------------------------------------------------- #
# Idea: an attacker observes a model's output behaviour. If a model was trained
# on a sample it tends to be more confident, lower-loss, and often correct on
# that sample compared with unseen data. We train a light-weight binary attacker
# to separate "members" (retain-train data the model was trained on) from
# "non-members" (held-out test data), then ask it about the forget samples.
# After successful unlearning the forget samples should look like non-members,
# so the fraction still flagged as members drops towards the non-member baseline.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_prob(data_loader, model, device):
    """Collect the softmax probability vectors produced by ``model``."""
    model.eval()
    probs = []
    for batch in data_loader:
        data = batch[0].to(device)
        output = model(data)
        probs.append(F.softmax(output, dim=-1).detach().cpu())
    return torch.cat(probs)


@torch.no_grad()
def collect_attack_features(data_loader, model, device, max_samples=None):
    """Collect multi-feature black-box attack signals.

    Features:
      1. prediction entropy
      2. maximum predicted probability
      3. top-1 minus top-2 probability gap
      4. ground-truth class probability
      5. per-sample cross-entropy loss
      6. correctness indicator

    The repository datasets return ``(image, fine_label, coarse_label)`` and the
    classifier predicts the 20 CIFAR-100 coarse labels, so the coarse label is
    used as the ground truth for features 4-6.
    """
    model.eval()
    features = []
    eps = 1e-12

    seen = 0
    for batch in data_loader:
        data = batch[0].to(device)
        output = model(data)
        prob = F.softmax(output, dim=-1).detach()

        ent = entropy(prob).unsqueeze(1)
        top2 = torch.topk(prob, k=2, dim=1).values
        max_prob = top2[:, 0:1]
        margin = (top2[:, 0] - top2[:, 1]).unsqueeze(1)

        # Prefer the coarse label because the model is a 20-way classifier.
        if len(batch) >= 3:
            labels = batch[2].to(device)
        else:
            labels = batch[1].to(device)

        labels = labels.long()
        row_idx = torch.arange(prob.size(0), device=device)
        true_prob = prob[row_idx, labels].clamp(min=eps).unsqueeze(1)
        sample_loss = (-true_prob.log()).detach()
        correct = (prob.argmax(dim=1) == labels).float().unsqueeze(1)

        batch_features = torch.cat([ent, max_prob, margin, true_prob, sample_loss, correct], dim=1).cpu()
        if max_samples is not None:
            remaining = max_samples - seen
            if remaining <= 0:
                break
            batch_features = batch_features[:remaining]
        features.append(batch_features)
        seen += len(batch_features)

        if max_samples is not None and seen >= max_samples:
            break

    return torch.cat(features).numpy()


def get_membership_attack_data(retain_loader, forget_loader, test_loader, model, device, max_samples=None):
    """Build (feature, label) sets for the membership-inference attacker.

    Members     (label 1): retain-train samples (seen during training).
    Non-members (label 0): held-out test samples (never seen).
    Query set             : forget-train samples (were members before unlearning).
    Feature               : confidence / entropy / loss / correctness signals.
    """
    retain_features = collect_attack_features(retain_loader, model, device, max_samples=max_samples)
    forget_features = collect_attack_features(forget_loader, model, device, max_samples=max_samples)
    test_features = collect_attack_features(test_loader, model, device, max_samples=max_samples)

    X_r = np.concatenate([retain_features, test_features], axis=0)
    Y_r = np.concatenate([np.ones(len(retain_features)), np.zeros(len(test_features))])

    X_f = forget_features
    Y_f = np.ones(len(forget_features))
    return X_f, Y_f, X_r, Y_r


def get_membership_attack_prob(retain_loader, forget_loader, test_loader, model, device, max_samples=None):
    """Fraction of forget samples the attacker still classifies as 'member'.

    Lower is better: a value close to the non-member baseline means the model
    no longer leaks that the forget data was used for training. A value close
    to 1 means the forget information is still fully recoverable.
    """
    X_f, Y_f, X_r, Y_r = get_membership_attack_data(
        retain_loader, forget_loader, test_loader, model, device, max_samples=max_samples
    )
    try:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        )
        clf.fit(X_r, Y_r)
        results = clf.predict(X_f)
    except Exception:
        # Keep a simple fallback for very small smoke-test datasets.
        clf = SVC(C=3, gamma="auto", kernel="rbf")
        clf.fit(X_r, Y_r)
        results = clf.predict(X_f)
    return float(results.mean())


# --------------------------------------------------------------------------- #
# Metric 2: Zero Retrain Forgetting (ZRF) score
# --------------------------------------------------------------------------- #
# Idea: a perfectly forgotten class should trigger the same (essentially
# random) reaction as a network that was never trained. ZRF measures how close
# the unlearned model's output distribution on the forget set is to that of a
# randomly-initialised "incompetent" teacher, via Jensen-Shannon divergence.
#   ZRF = 1 - mean_JS(student, incompetent_teacher)   in [0, 1]
# Near 1 -> behaves like an untrained net on forget data (good forgetting).
# Near 0 -> still responds confidently / distinctively (poor forgetting).
# --------------------------------------------------------------------------- #
def _js_divergence(p, q, eps=1e-12):
    """Batched Jensen-Shannon divergence (nats) between prob matrices [B, C]."""
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=1)
    kl_qm = (q * (q / m).log()).sum(dim=1)
    return 0.5 * kl_pm + 0.5 * kl_qm


@torch.no_grad()
def compute_zrf(model, unlearning_teacher, forget_loader, device):
    """Zero Retrain Forgetting score in [0, 1] (higher = better forgetting)."""
    model.eval()
    unlearning_teacher.eval()
    ln2 = torch.log(torch.tensor(2.0)).item()

    total, num_samples = 0.0, 0
    for batch in forget_loader:
        x = batch[0].to(device)
        student_out = F.softmax(model(x), dim=1)
        teacher_out = F.softmax(unlearning_teacher(x), dim=1)
        js = _js_divergence(student_out, teacher_out) / ln2  # normalise to [0, 1]
        total += js.sum().item()
        num_samples += x.size(0)

    return 1.0 - total / max(num_samples, 1)
