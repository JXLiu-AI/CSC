"""Input-only CSC. All image tensors are in [0, 1]."""

import torch
import torch.nn.functional as F

from .views import rtpt_make_views


def sacu(features, anchors, temperature=0.1):
    """Return the affinity to maximize, not a normalized divergence."""
    z = F.normalize(features.float(), dim=-1)
    u = F.normalize(anchors.detach(), dim=-1)
    return torch.logsumexp((z @ u.T) / temperature, dim=(0, 1))


def project(delta, images):
    return torch.maximum(torch.minimum(delta, 1 - images), -images)


def optimize(encode, images, cfg, steps, anchors=None):
    """TTC trajectory aggregation with optional semantic guidance."""
    images = images.detach()
    radius, step = cfg.ttc_eps / 255.0, cfg.ttc_step_size / 255.0
    if radius <= 0:
        return torch.zeros_like(images)
    initial = project(torch.zeros_like(images).uniform_(-radius, radius), images)
    if not steps:
        return initial
    with torch.no_grad():
        reference = encode(images)
    path = [initial]
    for index in range(steps):
        delta = path[-1].detach().requires_grad_()
        features = encode(images + delta)
        diff = features - reference
        if index == 0:
            ratio = diff.detach().norm(dim=-1) / reference.norm(dim=-1)
            sign = (cfg.tau_thres - ratio).sign()
        score = diff.pow(2).sum(1).sum()
        if anchors is not None and cfg.lambda_cm > 0:
            score = score + cfg.lambda_cm * sacu(
                features, anchors, cfg.sacu_temperature
            )
        (grad,) = torch.autograd.grad(score, delta)
        update = (delta.detach() + step * grad.sign()).clamp(-radius, radius)
        path.append(project(update, images))

    # High initial feature drift keeps the random start, not the final step.
    t = torch.arange(steps + 1, device=images.device)
    weights = torch.exp(sign[:, None] * t * cfg.beta)
    weights /= weights.sum(dim=1, keepdim=True)
    start = torch.zeros_like(weights)
    start[:, 0] = 1
    weights = torch.where(sign[:, None] > 0, weights, start)
    return (weights[:, :, None, None, None] * torch.stack(path, dim=1)).sum(dim=1)


class CSC:
    def __init__(self, encode, classify, texts, cfg):
        if type(cfg.warmup_steps) is not int or cfg.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        for name in ("sacu_temperature", "sharpen_temperature"):
            value = getattr(cfg, name)
            if not 0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        self.encode = encode
        self.classify = classify
        self.texts = texts.detach().float()
        self.cfg = cfg

    @torch.no_grad()
    def ensemble(self, images, n, sigma):
        views = rtpt_make_views(images, n, sigma)
        return torch.stack([self.classify(x) for x in views]).mean(dim=0)

    @torch.no_grad()
    def predict(self, images):
        single = self.classify(images)
        top = single.softmax(dim=1).topk(2, dim=1).values
        multi = self.ensemble(images, self.cfg.views, self.cfg.sigma)
        mask = (top[:, 0] - top[:, 1]) < self.cfg.margin_threshold
        return torch.where(mask[:, None], multi, single)

    def clean(self, images, logits):
        # The historical clean branch uses hard pseudo-labels, not warm-up.
        anchors = self.texts[logits.argmax(dim=1)]
        delta = optimize(self.encode, images, self.cfg, self.cfg.ttc_steps, anchors)
        return self.predict(images + delta)

    def defend(self, images):
        cfg = self.cfg
        anchor_images = images
        if cfg.warmup_steps:
            anchor_images = images + optimize(
                self.encode, images, cfg, cfg.warmup_steps
            )
        logits = self.ensemble(anchor_images, max(cfg.views, 4), max(cfg.sigma, 0.25))
        probs = logits.softmax(dim=1) ** (1.0 / cfg.sharpen_temperature)
        anchors = (probs / probs.sum(dim=1, keepdim=True)) @ self.texts
        # Warm-up only estimates targets. Restart from the attacked image.
        delta = optimize(self.encode, images, cfg, cfg.ttc_steps, anchors)
        return self.predict(images + delta)
