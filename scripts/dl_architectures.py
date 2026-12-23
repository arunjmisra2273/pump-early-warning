"""
Training-only PyTorch architectures (MLPDenoisingAE, Conv1DAutoencoder) plus ONNX export with automated PyTorch-vs-ORT parity checks (<1e-4).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class MLPDenoisingAE(nn.Module):
    """Compact nonlinear counterpart to PCA on the 588 rolling features (~375k params)."""

    def __init__(self, in_dim: int = 588, latent_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class Conv1DAutoencoder(nn.Module):
    """Compact temporal Conv1D Autoencoder on (B, 49, 60) raw sensor windows (~85k params)."""

    def __init__(self, n_channels: int = 49) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, stride=2, padding=2),  # 60 -> 30
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2),          # 30 -> 15
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 32, kernel_size=3, stride=3, padding=0),          # 15 -> 5
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 64, kernel_size=3, stride=3, padding=0),  # 5 -> 15
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),  # 15 -> 30
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose1d(64, n_channels, kernel_size=4, stride=2, padding=1),  # 30 -> 60
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def export_and_verify_onnx(model: nn.Module, sample_shape: tuple[int, ...], out_path: Path) -> float:
    """Export PyTorch model to CPU ONNX with dynamic batch axis and verify numeric parity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(4, *sample_shape, dtype=torch.float32)

    exported = False
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        exported = True
    except Exception:
        pass

    if not exported:
        batch_dim = torch.export.Dim("batch", min=1, max=16384)
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(out_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
        )

    # Verify parity across two distinct batch sizes (B=1 and B=7)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    max_diff = 0.0
    with torch.no_grad():
        for b in (1, 7):
            test_in = torch.randn(b, *sample_shape, dtype=torch.float32)
            pt_out = model_cpu(test_in).numpy()
            ort_out = sess.run([out_name], {in_name: test_in.numpy()})[0]
            max_diff = max(max_diff, float(np.max(np.abs(pt_out - ort_out))))

    assert max_diff < 1e-4, f"ONNX parity check failed ({out_path.name}): max_diff={max_diff}"
    return max_diff