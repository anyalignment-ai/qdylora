"""Optional compile-time Modal container images for qDyLoRA.

Controlled by ``QDYLORA_MODAL_IMAGE_TIER``:
* ``"standard"`` (default): Fast-building PyTorch + Triton + Transformers + PEFT + ``flash-linear-attention``
  image covering Gemma 4 (all sizes + MoE), Llama/Mistral/Qwen 2/3, and Qwen 3.5/3.8 Triton GDN kernels.
* ``"qwen-gdn-compiled"``: Compiles SM89/SM90/SM100 C++20 ``causal-conv1d`` and installs ``flash-qla`` TileLang
  Gated DeltaNet kernels at image-build time for peak Qwen 3.5/3.8 throughput on H100/H200/B200/B300.
"""

from __future__ import annotations

import inspect
import os
import shlex
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "qdylora"
MODAL_DIR = REPO_ROOT / "modal_app"


def _build_causal_conv1d() -> None:
    """Compile causal-conv1d 1.7.0 with C++20 for Ada (SM89), Hopper (SM90), and Blackwell (SM100)."""
    import hashlib
    import io
    import os
    import subprocess
    import tarfile
    import tempfile
    import urllib.request
    from pathlib import Path

    cuda_lib = Path(os.environ["CUDA_HOME"]) / "lib"
    if not (cuda_lib / "libcudart.so").exists():
        runtime = sorted(cuda_lib.glob("libcudart.so.*"))[0]
        (cuda_lib / "libcudart.so").symlink_to(runtime.name)
    url = (
        "https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/"
        "causal_conv1d-1.7.0.tar.gz"
    )
    data = urllib.request.urlopen(url).read()
    assert hashlib.sha256(data).hexdigest() == "3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b"
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(tmp, filter="data")
        source = Path(tmp) / "causal_conv1d-1.7.0"
        setup = source / "setup.py"
        text = setup.read_text()
        marker = "    # HACK: The compiler flag"
        text = text.replace(
            marker,
            '    cc_flag = ["-gencode", "arch=compute_89,code=sm_89", '
            '"-gencode", "arch=compute_90,code=sm_90", "-gencode", "arch=compute_100,code=sm_100"]\n\n' + marker,
        )
        marker2 = "    ext_modules.append("
        text = text.replace(
            marker2,
            '    extra_compile_args["cxx"].append("-std=c++20")\n'
            '    extra_compile_args["nvcc"].append("-std=c++20")\n\n' + marker2,
        )
        setup.write_text(text)
        os.environ["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
        subprocess.run(["python", "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(source)], check=True)


def build_image(tier: str | None = None) -> modal.Image:
    chosen = (tier or os.environ.get("QDYLORA_MODAL_IMAGE_TIER", "standard")).strip().lower()
    base = (
        modal.Image.from_registry("python:3.12-slim-bookworm")
        .apt_install("build-essential")
        .pip_install("torch>=2.10.0")
        .pip_install(
            "transformers>=5.3.0",
            "accelerate",
            "peft>=0.17.0",
            "safetensors>=0.5.0",
            "huggingface_hub>=0.28.0",
            "tokenizers>=0.21.0",
            "jinja2>=3.1.0",
            "triton>=3.3.0",
            "wandb>=0.19.0",
            "flash-linear-attention>=0.4.0",
        )
        .env(
            {
                "PYTHONPATH": "/root/src:/root",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            }
        )
    )
    if chosen == "qwen-gdn-compiled":
        base = (
            base.pip_install("ninja", "packaging", "cuda-toolkit[nvcc,cccl]")
            .env({"CUDA_HOME": "/usr/local/lib/python3.12/site-packages/nvidia/cu13", "MAX_JOBS": "4"})
            .run_commands(
                "python -c "
                + shlex.quote(
                    "exec(" + repr(inspect.getsource(_build_causal_conv1d) + "\n_build_causal_conv1d()\n") + ")"
                )
            )
            .pip_install("flash-qla")
        )
    elif chosen != "standard":
        raise ValueError(f"QDYLORA_MODAL_IMAGE_TIER must be 'standard' or 'qwen-gdn-compiled', got {chosen!r}")
    return base.add_local_dir(SRC_DIR, "/root/src/qdylora", ignore=["**/__pycache__"]).add_local_dir(
        MODAL_DIR, "/root/modal_app", ignore=["**/__pycache__"]
    )
