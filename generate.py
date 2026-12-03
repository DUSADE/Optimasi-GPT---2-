"""
generate.py: Menjalankan inferensi dan text generation lokal menggunakan GPT-2 pada GPU RTX.
"""

import time
import torch
from model import GPT, GPTConfig


def generate_text(prompt_tokens=None, max_new_tokens=50, device="cuda"):
    print("=" * 60)
    print("      DEMO INFERENSI / TEXT GENERATION GPT-2 LOKAL")
    print("=" * 60)
    print(f"Device        : {torch.cuda.get_device_name(0)}")

    # Inisialisasi arsitektur GPT-2 Small (124M)
    config = GPTConfig(
        block_size=1024,
        vocab_size=50257,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0
    )
    model = GPT(config).to(device)
    model.eval()

    # Input token awal (jika tidak disediakan, gunakan token awal standar)
    if prompt_tokens is None:
        # Contoh 5 token awal acak
        torch.manual_seed(1337)
        idx = torch.randint(0, config.vocab_size, (1, 5), device=device)
    else:
        idx = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    print(f"\nMemulai generasi {max_new_tokens} token baru...")
    t0 = time.perf_counter()

    # Autoregressive generation loop
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Potong konteks jika melebihi block_size
            idx_cond = idx if idx.size(1) <= config.block_size else idx[:, -config.block_size:]
            # Forward pass untuk mendapatkan logits token terakhir
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]  # (B, vocab_size)
            # Ambil token dengan probabilitas tertinggi (greedy) atau multinomial
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            # Sambungkan token baru ke rangkaian input
            idx = torch.cat((idx, next_token), dim=1)

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    tokens_per_sec = max_new_tokens / total_time

    print(f"[OK] Selesai membangkitkan {max_new_tokens} token.")
    print(f"Waktu Eksekusi : {total_time:.3f} detik")
    print(f"Speed Generasi : {tokens_per_sec:.2f} token/detik")
    print(f"VRAM Digunakan : {torch.cuda.memory_allocated() / (1024**2):.2f} MB")
    print(f"Sequence Token ID Terbentuk:\n{idx[0].tolist()}")
    print("=" * 60)


if __name__ == "__main__":
    generate_text(max_new_tokens=40)
