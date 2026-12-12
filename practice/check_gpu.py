import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    print("Supported architectures:", torch.cuda.get_arch_list())

    # A real computation on the GPU: multiply two 4096 x 4096 matrices
    a = torch.randn(4096, 4096, device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    print("GPU matrix multiply OK, result shape:", tuple(b.shape))
