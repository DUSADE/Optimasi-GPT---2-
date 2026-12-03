# Optimasi Efisiensi GPU Memory pada GPT-2 Menggunakan Activation Checkpointing

Proyek ini menganalisis dan mengoptimalkan penggunaan memori GPU (VRAM) saat melakukan *training* model **GPT-2 Small (124,44 juta parameter)** pada GPU dengan kapasitas VRAM terbatas (**NVIDIA GeForce RTX 4060 Laptop GPU 8 GB**) menggunakan teknik **Activation Checkpointing** (`torch.utils.checkpoint`).

---

## Struktur File

| File | Deskripsi |
| :--- | :--- |
| `model.py` | Arsitektur inti GPT-2 Small (Embedding, 12 Transformer `Block`, `CausalSelfAttention`, `MLP`) dengan opsi `use_checkpointing`. |
| `baseline.py` | Skrip *training loop* sebelum optimasi (`use_checkpointing=False`), menyimpan seluruh *intermediate activations* di VRAM. |
| `optimized.py` | Skrip *training loop* sesudah optimasi (`use_checkpointing=True`), mengaktifkan *Activation Checkpointing*. |
| `benchmark.py` | Skrip otomasi benchmark (menjalankan Baseline dan Optimized masing-masing beberapa *trials*, mengekspor CSV, dan membuat grafik). |
| `generate.py` | Demo inferensi teks lokal secara autoregresif di GPU. |
| `verify_env.py` | Skrip verifikasi deteksi GPU, kapasitas VRAM, dan dukungan CUDA pada PyTorch. |
| `requirements.txt` | Daftar dependensi Python (PyTorch CUDA 12.6, NumPy, Pandas, Matplotlib, tqdm). |
| `benchmark_results.csv` | Data hasil pengujian aktual (5 trial Baseline + 5 trial Optimized). |
| `benchmark_comparison_chart.png` | Grafik perbandingan *Peak Memory* dan *Step Time*. |

---

## Cara Menjalankan

### 1. Persiapan Environment
Pastikan Python dan GPU NVIDIA dengan driver CUDA sudah terpasang, lalu buat virtual environment dan instal dependensi:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verifikasi GPU & CUDA
Pastikan PyTorch mengenali GPU dan CUDA berjalan normal:

```powershell
python verify_env.py
```

### 3. Menjalankan Baseline (Tanpa Checkpointing)
```powershell
python baseline.py --batch_size 2 --seq_len 1024 --n_steps 10 --warmup_steps 3
```

### 4. Menjalankan Optimized (Dengan Activation Checkpointing)
```powershell
python optimized.py --batch_size 2 --seq_len 1024 --n_steps 10 --warmup_steps 3
```

### 5. Menjalankan Benchmark Otomatis
Menjalankan Baseline dan Optimized secara bergantian (default 5 *trials*), membersihkan cache VRAM antar-uji, lalu menyimpan hasil ke `benchmark_results.csv` dan `benchmark_comparison_chart.png`:

```powershell
python benchmark.py --trials 5 --batch_size 2 --seq_len 1024 --n_steps 10 --warmup_steps 3
```

### 6. Demo Inferensi Teks
```powershell
python generate.py
```

---

## Trade-Off Program (Baseline vs Optimized)

Secara matematis dan arsitektural, **Baseline** dan **Optimized** menggunakan model GPT-2 Small yang 100% identik. Perbedaannya hanya pada strategi pengelolaan memori VRAM di dalam `model.py`:

| Aspek | Baseline (`use_checkpointing=False`) | Optimized (`use_checkpointing=True`) |
| :--- | :--- | :--- |
| **Strategi Memori** | *Store All* — menyimpan seluruh *intermediate activations* dari 12 Transformer Block di VRAM. | *Discard & Recompute* — hanya menyimpan input `x` tiap Block saat *forward pass*, lalu menghitung ulang aktivasi saat *backward pass*. |
| **Konsumsi VRAM** | Tinggi ($\approx 5{,}4\text{ GB}$ pada `batch_size=2`). Rentan *paging* ke RAM atau *CUDA Out of Memory (OOM)* saat `batch_size` dinaikkan. | Jauh lebih hemat ($\approx 3{,}15\text{ GB}$ pada `batch_size=2`), membebaskan ruang VRAM untuk *batch size* lebih besar. |
| **Kecepatan Komputasi** | Lebih cepat per langkah karena aktivasi langsung dibaca dari VRAM tanpa hitung ulang. | Ada *overhead* waktu komputasi ($\approx +25{,}68\%$) karena *Tensor Cores* melakukan *re-compute* lokal per Block saat *backward pass*. |
| **Akurasi / Loss** | Identik | Identik (tidak ada degradasi presisi gradien). |

**Ringkasan Trade-Off:** Teknik *Activation Checkpointing* menukar sedikit tambahan waktu komputasi (*compute overhead*) demi penghematan memori VRAM yang signifikan agar model tetap muat di GPU 8 GB tanpa *CUDA OOM* maupun *PCIe paging thrashing*.

---

## Hasil Perbandingan Benchmark

Pengujian dilakukan menggunakan `benchmark.py` (`--trials 5 --batch_size 2 --seq_len 1024 --n_steps 10 --warmup_steps 3`) pada **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**:

| Metrik | Baseline (Without Checkpointing) | Optimized (With Checkpointing) | Perubahan |
| :--- | :---: | :---: | :---: |
| **Peak Allocated Memory** | $5.400{,}25 \pm 0{,}95\text{ MB}$ | $3.150{,}98 \pm 0{,}00\text{ MB}$ | **Hemat $41{,}65\%$ ($-2.249{,}27\text{ MB}$)** |
| **Peak Reserved Memory** | $5.702{,}00 \pm 0{,}00\text{ MB}$ | $4.104{,}00 \pm 0{,}00\text{ MB}$ | **Hemat $28{,}03\%$ ($-1.598{,}00\text{ MB}$)** |
| **Avg Step Time** | $401{,}76 \pm 2{,}28\text{ ms}$ | $504{,}95 \pm 5{,}82\text{ ms}$ | **Overhead $+25{,}68\%$ ($+103{,}19\text{ ms}$)** |
| **Throughput** | $5.094{,}88 \pm 27{,}80\text{ tok/s}$ | $4.050{,}60 \pm 46{,}95\text{ tok/s}$ | Turun $-20{,}50\%$ |
| **Final Training Loss** | $9{,}2995$ | $9{,}2995$ | **Identik ($0{,}00\%$ berubah)** |

![Perbandingan Benchmark](benchmark_comparison_chart.png)
