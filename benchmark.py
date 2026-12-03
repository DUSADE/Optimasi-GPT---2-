"""
benchmark.py: Pengujian komparatif otomatis Baseline vs Optimized (Activation Checkpointing).
Menjalankan minimal 5 iterasi pengujian, mencatat ke CSV, dan menghasilkan visualisasi grafik.
"""

import os
import gc
import csv
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from baseline import run_baseline
from optimized import run_optimized


def reset_gpu():
    """Membersihkan cache memori GPU dan garbage collector secara tuntas."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def run_benchmark_suite(trials=5, batch_size=8, seq_len=1024, n_steps=20, warmup_steps=5):
    print("#" * 70)
    print("      BENCHMARK SUITE: BASELINE VS ACTIVATION CHECKPOINTING")
    print("#" * 70)
    print(f"Device        : {torch.cuda.get_device_name(0)}")
    print(f"Jumlah Trial  : {trials} kali per konfigurasi")
    print(f"Batch Size    : {batch_size}")
    print(f"Seq Length    : {seq_len}")
    print(f"Steps / Trial : {n_steps} (Warmup: {warmup_steps})")
    print("#" * 70)

    results_data = []

    # 1. Menjalankan Uji BASELINE
    print("\n>>> MEMULAI PENGUJIAN KELOMPOK A: BASELINE (TANPA CHECKPOINTING) <<<")
    baseline_records = []
    for t in range(1, trials + 1):
        print(f"\n[Baseline Trial {t}/{trials}]")
        reset_gpu()
        res = run_baseline(batch_size=batch_size, seq_len=seq_len, n_steps=n_steps, warmup_steps=warmup_steps)
        res["trial"] = t
        baseline_records.append(res)
        results_data.append(res)

    # 2. Menjalankan Uji OPTIMIZED
    print("\n>>> MEMULAI PENGUJIAN KELOMPOK B: OPTIMIZED (DENGAN ACTIVATION CHECKPOINTING) <<<")
    optimized_records = []
    for t in range(1, trials + 1):
        print(f"\n[Optimized Trial {t}/{trials}]")
        reset_gpu()
        res = run_optimized(batch_size=batch_size, seq_len=seq_len, n_steps=n_steps, warmup_steps=warmup_steps)
        res["trial"] = t
        optimized_records.append(res)
        results_data.append(res)

    # 3. Export ke CSV
    csv_file = "benchmark_results.csv"
    df_raw = pd.DataFrame(results_data)
    df_raw.to_csv(csv_file, index=False)
    print(f"\n[OK] Seluruh data pengujian berhasil disimpan ke: {csv_file}")

    # 4. Agregasi Statistik (Mean & Std)
    df_b = pd.DataFrame(baseline_records)
    df_o = pd.DataFrame(optimized_records)

    b_mem_alloc_mean = df_b["peak_allocated_mb"].mean()
    b_mem_alloc_std = df_b["peak_allocated_mb"].std()
    o_mem_alloc_mean = df_o["peak_allocated_mb"].mean()
    o_mem_alloc_std = df_o["peak_allocated_mb"].std()

    b_mem_res_mean = df_b["peak_reserved_mb"].mean()
    b_mem_res_std = df_b["peak_reserved_mb"].std()
    o_mem_res_mean = df_o["peak_reserved_mb"].mean()
    o_mem_res_std = df_o["peak_reserved_mb"].std()

    b_time_mean = df_b["avg_step_time_ms"].mean()
    b_time_std = df_b["avg_step_time_ms"].std()
    o_time_mean = df_o["avg_step_time_ms"].mean()
    o_time_std = df_o["avg_step_time_ms"].std()

    b_thru_mean = df_b["throughput_tokens_sec"].mean()
    b_thru_std = df_b["throughput_tokens_sec"].std()
    o_thru_mean = df_o["throughput_tokens_sec"].mean()
    o_thru_std = df_o["throughput_tokens_sec"].std()

    # Perhitungan Formula
    # Memory Savings (%) = ((Memory Before - Memory After) / Memory Before) * 100%
    mem_alloc_savings = ((b_mem_alloc_mean - o_mem_alloc_mean) / b_mem_alloc_mean) * 100.0
    mem_res_savings = ((b_mem_res_mean - o_mem_res_mean) / b_mem_res_mean) * 100.0
    time_overhead = ((o_time_mean - b_time_mean) / b_time_mean) * 100.0

    print("\n" + "=" * 80)
    print("                    RINGKASAN HASIL PERBANDINGAN KOMPUTASI")
    print("=" * 80)
    print(f"{'Metrik Pengukuran':<30} | {'Baseline (Mean ± Std)':<22} | {'Optimized (Mean ± Std)':<22} | {'Perubahan (%)'}")
    print("-" * 92)
    print(f"{'Peak Allocated Memory (MB)':<30} | {b_mem_alloc_mean:7.2f} ± {b_mem_alloc_std:5.2f} MB     | {o_mem_alloc_mean:7.2f} ± {o_mem_alloc_std:5.2f} MB     | -{mem_alloc_savings:5.2f}% (Hemat)")
    print(f"{'Peak Reserved Memory (MB)':<30} | {b_mem_res_mean:7.2f} ± {b_mem_res_std:5.2f} MB     | {o_mem_res_mean:7.2f} ± {o_mem_res_std:5.2f} MB     | -{mem_res_savings:5.2f}% (Hemat)")
    print(f"{'Avg Step Time (ms)':<30} | {b_time_mean:7.2f} ± {b_time_std:5.2f} ms     | {o_time_mean:7.2f} ± {o_time_std:5.2f} ms     | +{time_overhead:5.2f}% (Overhead)")
    print(f"{'Throughput (tokens/s)':<30} | {b_thru_mean:7.2f} ± {b_thru_std:5.2f} t/s    | {o_thru_mean:7.2f} ± {o_thru_std:5.2f} t/s    | {((o_thru_mean - b_thru_mean)/b_thru_mean)*100:5.2f}%")
    print("=" * 92)

    # 5. Pembuatan Grafik Visualisasi
    plot_results(df_b, df_o, mem_alloc_savings, time_overhead)


def plot_results(df_b, df_o, mem_savings, time_overhead):
    """Menghasilkan grafik visualisasi ilmiah untuk laporan akademik."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Peak GPU Memory Comparison
    labels = ["Peak Allocated", "Peak Reserved"]
    baseline_mem = [df_b["peak_allocated_mb"].mean(), df_b["peak_reserved_mb"].mean()]
    baseline_mem_err = [df_b["peak_allocated_mb"].std(), df_b["peak_reserved_mb"].std()]
    optimized_mem = [df_o["peak_allocated_mb"].mean(), df_o["peak_reserved_mb"].mean()]
    optimized_mem_err = [df_o["peak_allocated_mb"].std(), df_o["peak_reserved_mb"].std()]

    x = np.arange(len(labels))
    width = 0.35

    rects1 = axes[0].bar(x - width/2, baseline_mem, width, yerr=baseline_mem_err, capsize=5, label="Baseline", color="#e74c3c", alpha=0.9)
    rects2 = axes[0].bar(x + width/2, optimized_mem, width, yerr=optimized_mem_err, capsize=5, label="Optimized (Checkpointing)", color="#2ecc71", alpha=0.9)

    axes[0].set_ylabel("GPU Memory (MB)", fontsize=12, fontweight="bold")
    axes[0].set_title(f"GPU Memory Comparison\n(Allocated Savings: {mem_savings:.1f}%)", fontsize=13, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=11)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Label data di atas bar
    for rect in rects1:
        h = rect.get_height()
        axes[0].annotate(f"{h:.1f} MB", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        axes[0].annotate(f"{h:.1f} MB", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Plot 2: Execution Time & Throughput Comparison
    labels_perf = ["Step Time (ms)", "Throughput (x10 tok/s)"]
    baseline_perf = [df_b["avg_step_time_ms"].mean(), df_b["throughput_tokens_sec"].mean() / 10.0]
    optimized_perf = [df_o["avg_step_time_ms"].mean(), df_o["throughput_tokens_sec"].mean() / 10.0]

    x2 = np.arange(len(labels_perf))
    rects3 = axes[1].bar(x2 - width/2, baseline_perf, width, label="Baseline", color="#3498db", alpha=0.9)
    rects4 = axes[1].bar(x2 + width/2, optimized_perf, width, label="Optimized (Checkpointing)", color="#f39c12", alpha=0.9)

    axes[1].set_ylabel("Nilai Metrik", fontsize=12, fontweight="bold")
    axes[1].set_title(f"Computation Time & Throughput Trade-off\n(Time Overhead: +{time_overhead:.1f}%)", fontsize=13, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels_perf, fontsize=11)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.6)

    for rect in rects3:
        h = rect.get_height()
        axes[1].annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for rect in rects4:
        h = rect.get_height()
        axes[1].annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    chart_file = "benchmark_comparison_chart.png"
    plt.savefig(chart_file, dpi=300)
    print(f"[OK] Grafik visualisasi perbandingan disimpan ke: {chart_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Full Automated Benchmark Suite")
    parser.add_argument("--trials", type=int, default=5, help="Jumlah replikasi pengujian (minimal 5)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq_len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--n_steps", type=int, default=20, help="Jumlah step per trial")
    parser.add_argument("--warmup_steps", type=int, default=5, help="Jumlah step warmup")
    args = parser.parse_args()

    run_benchmark_suite(
        trials=args.trials,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        n_steps=args.n_steps,
        warmup_steps=args.warmup_steps
    )
