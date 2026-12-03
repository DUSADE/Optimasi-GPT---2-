"""
optimized.py: Implementasi training GPT-2 DENGAN Activation Checkpointing (Optimized).
Menggunakan konfigurasi model, dataset, optimizer, dan pengukuran yang identik dengan baseline.py.
"""

import time
import argparse
import torch
from model import GPT, GPTConfig


def run_optimized(batch_size=8, seq_len=1024, n_steps=20, warmup_steps=5, device="cuda"):
    print("=" * 65)
    print(" [OPTIMIZED] MENJALANKAN GPT-2 DENGAN ACTIVATION CHECKPOINTING")
    print("=" * 65)
    print(f"Device        : {torch.cuda.get_device_name(0)}")
    print(f"Batch Size    : {batch_size}")
    print(f"Seq Length    : {seq_len}")
    print(f"Total Steps   : {n_steps} (Warmup: {warmup_steps})")
    print(f"Checkpointing : AKTIF (Optimized via torch.utils.checkpoint)")

    # Inisialisasi konfigurasi GPT-2 Small (Identik dengan baseline, kecuali use_checkpointing=True)
    config = GPTConfig(
        block_size=seq_len,
        vocab_size=50257,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0,
        use_checkpointing=True  # OPTIMIZED: True
    )

    model = GPT(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=1e-1)

    num_params = model.get_num_params()
    print(f"Total Parameter: {num_params:,} ({num_params / 1e6:.2f}M)")

    # Dummy dataset yang realistis untuk language modeling (Seed identik dengan baseline)
    torch.manual_seed(42)
    inputs = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    # 1. Warm-up Iterations (Identik dengan baseline)
    print(f"\nMelakukan {warmup_steps} step warm-up...")
    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets=targets)
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize()
    # Reset statistik puncak memori sebelum benchmark sesungguhnya
    torch.cuda.reset_peak_memory_stats(device)

    # 2. Benchmark Measurement Loop
    print(f"Menjalankan benchmark {n_steps} step pengukuran...")
    step_times = []
    losses = []

    start_total_time = time.perf_counter()

    for step in range(n_steps):
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets=targets)
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        step_time = t1 - t0
        step_times.append(step_time)
        losses.append(loss.item())

    total_time = time.perf_counter() - start_total_time

    # 3. Metrik GPU Memory & Throughput
    peak_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    avg_step_time = sum(step_times) / len(step_times)
    total_tokens = batch_size * seq_len * n_steps
    tokens_per_sec = total_tokens / total_time
    final_loss = losses[-1]

    print("\n" + "-" * 40 + " HASIL PENGUKURAN " + "-" * 40)
    print(f"Peak Allocated Memory : {peak_allocated_mb:8.2f} MB")
    print(f"Peak Reserved Memory  : {peak_reserved_mb:8.2f} MB")
    print(f"Avg Step Time         : {avg_step_time * 1000:8.2f} ms")
    print(f"Total Execution Time  : {total_time:8.3f} s")
    print(f"Throughput            : {tokens_per_sec:8.2f} tokens/s")
    print(f"Final Loss            : {final_loss:8.4f}")
    print("-" * 98)

    # Membersihkan VRAM
    del model, optimizer, inputs, targets
    torch.cuda.empty_cache()

    return {
        "mode": "Optimized (With Checkpointing)",
        "peak_allocated_mb": peak_allocated_mb,
        "peak_reserved_mb": peak_reserved_mb,
        "avg_step_time_ms": avg_step_time * 1000,
        "total_time_s": total_time,
        "throughput_tokens_sec": tokens_per_sec,
        "loss": final_loss
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Optimized GPT-2 Training")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq_len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--n_steps", type=int, default=20, help="Number of benchmark steps")
    parser.add_argument("--warmup_steps", type=int, default=5, help="Number of warmup steps")
    args = parser.parse_args()

    run_optimized(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        n_steps=args.n_steps,
        warmup_steps=args.warmup_steps
    )
