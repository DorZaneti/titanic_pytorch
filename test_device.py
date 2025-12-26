"""
Device Detection Test

Tests GPU/CPU availability

Run: python test_device.py
"""

import torch
import time

print("=" * 70)
print(" " * 20 + "DEVICE DETECTION TEST")
print("=" * 70)

# PyTorch version
print("\n[1/4] PyTorch Version")
print("-" * 70)
print(f"   Version: {torch.__version__}")

# CUDA
print("\n[2/4] CUDA (NVIDIA GPU)")
print("-" * 70)
if torch.cuda.is_available():
    print("   ✓ CUDA Available")
    print(f"   ✓ Device: {torch.cuda.get_device_name(0)}")
    print(f"   ✓ Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("   ✗ CUDA Not Available")

# MPS
print("\n[3/4] MPS (Apple Silicon)")
print("-" * 70)
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print("   ✓ MPS Available")
    print("   ✓ Can use Apple Silicon GPU")
else:
    print("   ✗ MPS Not Available")

# Selected
print("\n[4/4] Selected Device")
print("-" * 70)
if torch.backends.mps.is_available():
    device = torch.device("mps")
    device_name = "Apple Silicon (MPS)"
elif torch.cuda.is_available():
    device = torch.device("cuda")
    device_name = f"NVIDIA GPU"
else:
    device = torch.device("cpu")
    device_name = "CPU"

print(f"   Device: {device}")
print(f"   Name: {device_name}")

# Speed test
print("\n" + "=" * 70)
print("SPEED TEST")
print("=" * 70)

size = 1000
X = torch.randn(size, size)

# CPU
print("\n[CPU Test]")
X_cpu = X.to('cpu')
start = time.time()
for _ in range(10):
    _ = torch.matmul(X_cpu, X_cpu)
cpu_time = time.time() - start
print(f"   Time: {cpu_time:.4f} seconds")

# GPU
if device.type != 'cpu':
    print(f"\n[{device_name} Test]")
    X_device = X.to(device)

    # Warm up
    for _ in range(5):
        _ = torch.matmul(X_device, X_device)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(10):
        _ = torch.matmul(X_device, X_device)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    gpu_time = time.time() - start
    print(f"   Time: {gpu_time:.4f} seconds")
    print(f"   Speedup: {cpu_time / gpu_time:.2f}x faster")

print("\n" + "=" * 70)
print("✓ TEST COMPLETE")
print("=" * 70)