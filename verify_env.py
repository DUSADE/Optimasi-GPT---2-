"""
verify_env.py: Skrip verifikasi environment Python, CUDA, PyTorch, dan spesifikasi GPU NVIDIA RTX.
"""

import sys
import os

def check_environment():
    print("=" * 60)
    print("        VERIFIKASI ENVIRONMENT CUDA & PYTORCH")
    print("=" * 60)
    print(f"Python Executable : {sys.executable}")
    print(f"Python Version    : {sys.version}")

    try:
        import torch
        print(f"PyTorch Version   : {torch.__version__}")
        print(f"CUDA Available    : {torch.cuda.is_available()}")

        if not torch.cuda.is_available():
            print("\n[PERINGATAN] CUDA tidak terdeteksi oleh PyTorch!")
            print("Pastikan PyTorch yang terinstall adalah versi dengan dukungan CUDA (misal: cu124 atau cu126).")
            return False

        device_count = torch.cuda.device_count()
        print(f"Jumlah GPU Aktif  : {device_count}")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"--- GPU #{i}: {props.name} ---")
            print(f"  Compute Capability : {props.major}.{props.minor}")
            print(f"  Total VRAM         : {vram_gb:.2f} GB ({props.total_memory / (1024 ** 2):.1f} MB)")
            print(f"  Multi-Processor (SM): {props.multi_processor_count}")

        # Test CUDA tensor allocation
        x = torch.randn(1000, 1000, device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        print("\n[OK] Alokasi dan operasi Matrix Multiplication pada GPU berhasil.")
        print(f"Memory Allocated Saat Ini : {torch.cuda.memory_allocated() / (1024**2):.2f} MB")
        print(f"Memory Reserved Saat Ini  : {torch.cuda.memory_reserved() / (1024**2):.2f} MB")
        print("=" * 60)
        return True

    except ImportError as e:
        print(f"\n[ERROR] Library tidak lengkap: {e}")
        return False

if __name__ == "__main__":
    check_environment()
