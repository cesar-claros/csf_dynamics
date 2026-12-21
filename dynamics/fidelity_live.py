"""Online versions of the A16 panel scores and one partner-specific FE head.

Fit the paper detectors once, then keep all reference statistics on the device.
Use batched algebra where the research implementations use host transfers,
per-image loops or validation checks. See the parity test against scores.all_scores.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from dynamics import paper_api, scores
from dynamics.config import NEIGHBORS


def scores8(logits: Tensor) -> Tensor:
    """Return the eight logit CSFs in panel order, with a single shared sort."""
    z = logits.double()
    p = z.softmax(1)
    ordered = p.sort(1, descending=True).values
    ranks = torch.arange(1, z.shape[1] + 1, device=z.device, dtype=z.dtype)
    eps = torch.finfo(z.dtype).eps
    return torch.stack(
        (
            ordered[:, 0],
            z.amax(1),
            z.logsumexp(1),
            -(ordered * (1 - ordered)).pow(0.1).sum(1),
            -(ordered.norm(p=0.1, dim=1) + eps).log() / 9,
            (p.square().sum(1) + eps).log(),
            -(ordered * ranks).sum(1),
            (p * (p + eps).log()).sum(1),
        ),
        dim=1,
    )


def _move(detector: Any, device: torch.device, names: str) -> Any:
    for name in names.split():
        setattr(detector, name, getattr(detector, name).to(device))
    return detector


class _Maha:
    """Cache the class terms of paper_api.maha_scores outside the timer."""

    def __init__(self, detector: Any, x: Tensor, labels: Tensor, device: torch.device):
        detector.compute_MahaDist_params(x, labels)
        means = torch.stack(detector.means).to(device)
        self.p = detector.precision.to(device)
        self.projection = means @ self.p
        self.offset = (self.projection * means).sum(1)

    def __call__(self, x: Tensor) -> Tensor:
        return (2 * x @ self.projection.T - self.offset).amax(1) - (
            (x @ self.p) * x
        ).sum(1)


class FeatureBank:
    """Fit the FE-23 reference statistics from the original LF training split."""

    def __init__(
        self, reference: dict[str, Tensor], w: Tensor, b: Tensor, device: torch.device
    ):
        """Use the panel's CPU reference tensors and linear head. Restore the default dtype."""
        paper_api.install()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            self._fit(reference, w.double(), b.double(), device)
        finally:
            torch.set_default_dtype(previous)

    def _fit(
        self, ref: dict[str, Tensor], w: Tensor, b: Tensor, device: torch.device
    ) -> None:
        from src import csfs
        from src.csfs.mahalanobis_pp import _l2_normalize_rows

        x, y = ref["feature"].double(), ref["labels"]
        cfg = paper_api._config(len(w))
        args = (paper_api._module(w, b), paper_api.STUDY, cfg)
        self.w, self.b = w.to(device), b.to(device)
        self.directions = normalize(self.w, eps=1e-8)
        self.reference = scores.unit_rows(x).to(device)
        self.squared = self.reference.square().sum(1)
        pn = csfs.pNML(*args)
        pn.compute_pNML_params(x)
        self.parallel, self.bottom = pn.p_parallel.to(device), pn.p_bot.to(device)
        self.fd = csfs.fDBD(*args)
        self.fd.compute_fDBD_params(x)
        _move(self.fd, device, "denominator_matrix mean_global_train")
        self.guide = csfs.NNGuide(*args)
        self.guide.compute_NNGuide_params(
            x,
            labels_train=y,
            logits_train=ref["logits"].double(),
            proportion=0.1,
            k_clusters=10,
        )
        _move(self.guide, device, "bank_guide")
        self.maha = _Maha(csfs.MahalanobisDistance(cfg), x, y, device)
        self.maha_pp = _Maha(csfs.MahalanobisPP(cfg), x, y, device)
        self.normalize_pp = _l2_normalize_rows
        self.nci = csfs.NCI(*args)
        self.nci.compute_NCI_params(x)
        _move(self.nci, device, "train_mean w")
        self.vim = csfs.ViMScore(*args)
        self.vim.compute_ViM_params(x)
        _move(self.vim, device, "u residual alpha")
        self.residual = csfs.ResidualScore(*args)
        self.residual.compute_Residual_params(x)
        _move(self.residual, device, "u residual")
        self._projections(args, x, y, device)

    def _projections(
        self, args: tuple, x: Tensor, y: Tensor, device: torch.device
    ) -> None:
        from src import csfs

        neco = csfs.NeCo(*args)
        neco.compute_NeCo_params(x)
        self.scaler = _move(neco.tss, device, "mean_ std_")
        self.mean = neco.pca_estimator.mean_.to(device)
        self.neco = neco.pca_estimator.components_[:100].to(device)
        del neco
        projection = csfs.ProjectionFiltering(*args, mode="global")
        projection.compute_ProjectionFiltering_params(
            x, labels=y, only_correct=False, variance_explained=0.9
        )
        self.pca_scaler = _move(projection.tss, device, "mean_ std_")
        pca = projection.pca_estimator
        d = int((pca.explained_variance_ratio_.cumsum(0) <= 0.9).sum()) + 1
        self.pca = pca.components_[:d].to(device)
        torch.manual_seed(0)
        np.random.seed(0)
        self.kernel = csfs.KernelPCA(*args, mode="global")
        self.kernel.compute_KernelPCA_params(
            x,
            labels=y,
            only_correct=False,
            temperature=1.0,
            n_landmarks=200,
            explained_variance=0.95,
            gamma=0.2,
            center_on="all",
            kernel="rbf",
        )
        _move(self.kernel, device, "X_ref K_c normalization u_q")

    def pnml(self, x: Tensor) -> Tensor:
        """Compute negative pNML regret on device for nonzero LF features."""
        unit = x / x.norm(dim=1, keepdim=True)
        aug = torch.cat((torch.ones_like(x[:, :1]), unit), dim=1)
        v = (aug @ self.parallel * aug).sum(1, keepdim=True)
        t = torch.maximum(v / (1 + v), (aug @ self.bottom * aug).sum(1, keepdim=True))
        p = (unit @ self.w.T + self.b).softmax(1)
        mass = (p / (p + (1 - p) * p.pow(t))).sum(1)
        return -mass.log() / math.log(len(self.w))

    def knn(self, x: Tensor) -> Tensor:
        """Return minus the k-th distance over the entire resident training bank."""
        q = scores.unit_rows(x)
        dist = q.square().sum(1, keepdim=True) + self.squared - 2 * q @ self.reference.T
        return (
            -dist.topk(NEIGHBORS, dim=1, largest=False)
            .values[:, -1]
            .clamp_min(0)
            .sqrt()
        )


def scores23(logits: Tensor, features: Tensor, bank: FeatureBank) -> Tensor:
    """Compute all 23 panel scores from the same LF forward pass and fitted bank."""
    x, z = features.double(), logits.double()
    # The feature-based recipes use a double-precision head on the LF features.
    head = x @ bank.w.T + bank.b
    energy = head.logsumexp(1)
    guide = bank.guide
    guidance = guide.knn_score(
        guide.bank_guide, guide.normalizer(x), k=guide.k_clusters
    )
    centered = bank.scaler.transform(x)
    neco = ((centered - bank.mean) @ bank.neco.T).norm(dim=1) / centered.norm(dim=1)
    pc = bank.pca_scaler.transform(x)
    reconstruction = bank.pca_scaler.inverse_transform(pc @ bank.pca.T @ bank.pca)
    norm = x.norm(dim=1)
    vim, res = bank.vim, bank.residual
    extra = torch.stack(
        (
            (len(bank.w) * head.softmax(1) - 1).abs().sum(1) * x.abs().sum(1),
            bank.pnml(x),
            (normalize(x, eps=1e-8) @ bank.directions.T).amax(1),
            bank.fd.get_scores(x, logits_eval=z),
            guidance * energy,
            neco,
            bank.maha(x),
            bank.maha_pp(bank.normalize_pp(x)),
            bank.nci.get_scores(x, logits_eval=z),
            energy - vim.alpha * ((x - vim.u) @ vim.residual).norm(dim=1),
            -((x - res.u) @ res.residual).norm(dim=1),
            -(reconstruction - x).norm(dim=1) / norm,
            bank.kernel.get_scores(x),
            bank.knn(x),
            norm,
        ),
        dim=1,
    )
    return torch.cat((scores8(z), extra), dim=1)


class Gate:
    """One deployed gate for one HF partner. High priority means acquire HF."""

    def __init__(
        self,
        model: dict[str, np.ndarray],
        partner: int,
        name: str,
        device: torch.device,
    ):
        """Slice the frozen transform and the selected partner's coefficients once."""
        self.name = name
        if name == "MSR":
            return
        self.width = {"FE-8": 8, "FE-23": 23}[name]
        g = list(model["gates"]).index(name)

        def resident(a: np.ndarray) -> Tensor:
            return torch.as_tensor(a, device=device, dtype=torch.double).contiguous()

        self.ref = resident(model["reference"][:, : self.width].T)
        self.knots = resident(np.r_[0.0, model["knots"]])
        d = self.width * len(self.knots)
        self.center = resident(model["center"][:d])
        self.scale = resident(model["scale"][:d])
        self.coef = resident(model["coef"][:d, partner, g])
        self.intercept = resident(model["intercept"][partner, g])

    def project(self, values: Tensor) -> Tensor:
        """Apply the development mid-ECDF, hinge basis, scaling and one ridge head."""
        x = values[:, : self.width].T.contiguous()
        ranks = torch.searchsorted(self.ref, x) + torch.searchsorted(
            self.ref, x, right=True
        )
        u = ranks.T.double() / (2 * self.ref.shape[1])
        basis = (u[:, :, None] - self.knots).clamp_min(0).flatten(1)
        return ((basis - self.center) / self.scale) @ self.coef + self.intercept

    def __call__(
        self, logits: Tensor, features: Tensor, bank: FeatureBank | None
    ) -> Tensor:
        if self.name == "MSR":
            return -logits.double().softmax(1).amax(1)
        if self.name == "FE-8":
            return self.project(scores8(logits))
        if bank is None:
            raise ValueError("FE-23 requires the fitted training bank")
        return self.project(scores23(logits, features, bank))
