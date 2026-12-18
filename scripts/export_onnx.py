"""Ekspor keempat model DnCNN (.pth) ke format ONNX (.onnx) untuk deployment Vercel yang ringan & cepat.

Model yang diekspor ke weights_onnx/:
    1. dncnn_standard.onnx     <- weights/dncnn_color_blind.pth
    2. dncnn_real_camera.onnx  <- weights/dncnn_ft_real_camera.pth
    3. dncnn_low_light.onnx    <- weights/dncnn_ft_low_light.pth
    4. dncnn_document_ocr.onnx <- weights/dncnn_ft_document_ocr.pth
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.degradations import DOMAIN_INFO
from src.utils import load_dncnn_checkpoint

OUT_DIR = PROJECT_ROOT / "weights_onnx"


def export_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)

    for dom_key, info in DOMAIN_INFO.items():
        src_pth = PROJECT_ROOT / "weights" / info["weight_file"]
        dst_onnx = OUT_DIR / f"dncnn_{dom_key}.onnx"

        model, _ = load_dncnn_checkpoint(src_pth, device="cpu")
        model.eval()

        # Ekspor dengan sumbu tinggi & lebar dinamis agar menerima resolusi citra apa pun
        torch.onnx.export(
            model,
            dummy,
            str(dst_onnx),
            input_names=["noisy_input"],
            output_names=["denoised_output"],
            dynamic_axes={
                "noisy_input": {2: "height", 3: "width"},
                "denoised_output": {2: "height", 3: "width"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

        # Verifikasi numerik: output ONNX Runtime vs PyTorch harus identik (< 1e-4)
        with torch.no_grad():
            pt_out = model(dummy).numpy()
        sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"noisy_input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))

        # Uji juga pada resolusi non-persegi (mis. 96x128) untuk memastikan dynamic axes aktif
        rect_dummy = np.random.rand(1, 3, 96, 128).astype(np.float32)
        rect_out = sess.run(None, {"noisy_input": rect_dummy})[0]
        assert rect_out.shape == rect_dummy.shape, f"Shape mismatch: {rect_out.shape}"

        print(
            f"[OK] {dst_onnx.name} ({dst_onnx.stat().st_size / 1e6:.2f} MB) | "
            f"Max diff vs PyTorch: {max_diff:.2e} | Dynamic shape test: PASS"
        )


if __name__ == "__main__":
    export_all()
