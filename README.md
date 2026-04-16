# 🚀 CUDA vs CPU Edge Detection (Sobel)

## 🔥 Project Overview
This project demonstrates **massive parallel computation using CUDA** by comparing CPU and GPU implementations of Sobel edge detection.

> Same algorithm. Same input. Completely different execution model.

---

## ⚡ Key Highlights
- 📸 Sobel Edge Detection (3×3)
- 🧠 CPU vs GPU comparison
- ⏱️ Detailed timing:
  - CPU Run 1
  - GPU Kernel Time
  - GPU Total Time (with memory transfer)
  - CPU Run 2
- 📊 Performance analysis (Pandas + Matplotlib)
- 📁 Clean modular pipeline

---

## 🧱 Project Structure
```
project/
├── images/                  # Input images (1.jpg ... 5.jpg)
├── edges/                   # Output edge images
├── sobel_cuda.cu            # CUDA + CPU implementation
├── results.csv              # Timing logs
├── analysis.py              # Graph + analysis script
├── stb_image.h
├── stb_image_write.h
├── README.md
```

---

## 🖥️ Requirements
- NVIDIA GPU (tested on RTX 4050)
- CUDA Toolkit
- Visual Studio (Windows)
- Python 3.x

### Python Libraries
```bash
pip install pandas matplotlib
```

---

## ⚙️ Build & Run

### Compile
```bash
nvcc sobel_cuda.cu -o sobel
```

### Execute
```bash
sobel.exe
```

---

## 📊 Sample Output
```
image | pixels | CPU1 | GPU kernel | GPU total | CPU2
```

Example:
```
1.jpg | 25958400 | 0.73 | 0.00048 | 0.0068 | 0.75
```

---

## 📈 Performance Analysis

### Observations
- CPU time scales **linearly with image size**
- GPU kernel time remains **extremely low**
- GPU total time slightly higher due to **memory transfer**
- First GPU run is slower (CUDA initialization)

---

## 🧠 Key Insights

### ⚡ Parallelism Advantage
- CPU → sequential execution
- GPU → thousands of threads processing pixels simultaneously

### 📉 Bottleneck Identified
- GPU computation is fast  
- Memory transfer is the limiting factor

### 🎯 Numerical Precision
- Minor output differences due to:
  - floating-point precision
  - threshold sensitivity

---

## 📊 Visualization

Run:
```bash
python analysis.py
```

Generates:
- Pixels vs Time
- CPU vs GPU comparison
- Speedup curves

---

## 🚀 Speedup

| Metric | Speedup |
|------|--------|
| Kernel Only | ~1000× |
| Total GPU | ~80–100× |

---

## 🧪 Learnings

- Parallel computing changes performance drastically
- GPUs excel at **data-parallel tasks**
- Small kernels → GPU underutilized but still faster
- Scaling workload increases GPU advantage

---

## 🔧 Future Improvements

- Shared memory optimization (CUDA)
- Larger kernels (Gaussian 15×15 / 25×25)
- Multi-image batching
- Compare with OpenCV

---

## 👤 Author
**Tarun Challa**

---

## ⭐ Final Takeaway
> Same computation. Different architecture. Massive difference.

