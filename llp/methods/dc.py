import torch

from .assignment import assign
from .base import PseudoLabelMethod


class LLPDC(PseudoLabelMethod):
    """LLP-DC: pseudo-labels that satisfy the proportion constraint, kept if their confidence reaches tau."""

    def pseudo_labels(self, probs, proportions):
        labels = torch.from_numpy(assign(probs.double().cpu().numpy(), proportions.cpu().numpy())).to(probs.device)
        confidence = probs.gather(2, labels.unsqueeze(2)).squeeze(2)
        return labels, (confidence >= self.args.tau).to(probs.dtype)
