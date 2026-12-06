"""Print what torch sees on the GPU.

Usage: uv run python scripts/check_gpu.py
Exit code 0 when CUDA is usable, 1 otherwise.
"""

import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("torch.cuda.is_available() = False")
        return 1

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        print(
            f"GPU {i}: {props.name} | VRAM total {total / 2**30:.2f} GiB, "
            f"free {free / 2**30:.2f} GiB | compute capability {props.major}.{props.minor}"
        )

    # Run one small kernel so a broken driver/runtime pairing fails here, not later.
    x = torch.randn(1024, 1024, device="cuda")
    torch.cuda.synchronize()
    print(f"matmul check: {(x @ x).sum().item():.1f}")
    print("torch.cuda.is_available() = True")
    return 0


if __name__ == "__main__":
    sys.exit(main())
