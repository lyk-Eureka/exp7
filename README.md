
---

# Image Denoising using U-Net (PyTorch)

This repository contains a PyTorch implementation of the **U-Net** architecture for image denoising tasks. The project evaluates the model's performance on **Additive White Gaussian Noise (AWGN)** across both single-channel (Grayscale) and three-channel (RGB) domains using the DIV2K dataset.

## 🌟 Key Features
* **Dual-Domain Support**: Independent pipelines for Grayscale and RGB denoising (`train.py` vs. `train_color.py`).
* **Dynamic Data Loading**: Custom `Dataset` class that adds Gaussian noise on-the-fly with configurable $\sigma$.
* **Hardware Optimized**: Implements **Automatic Mixed Precision (AMP)** for faster training and lower VRAM usage on NVIDIA GPUs.
* **Comprehensive Evaluation**: Automated testing scripts to calculate **PSNR** and **SSIM** across multiple noise levels ($\sigma=15, 25, 35, 50$).
* **Visualization**: Built-in tools to compare *Original*, *Noisy*, and *Denoised* results side-by-side.

## 📂 Project Structure
```text
.
├── model.py            # U-Net architecture (Encoder-Decoder with Skip Connections)
├── dataSet.py          # Custom DIV2K Dataset with on-the-fly noise injection
├── preprocess.py       # Data augmentation: Cropping large images into 256x256 patches
├── train.py            # Training script for Grayscale models
├── train_color.py      # Training script for Color (RGB) models
├── test.py             # Generalization test for Grayscale (multiple sigma levels)
├── test_color.py       # Generalization test for Color (multiple sigma levels)
├── visualize.py        # Inference and plotting for Grayscale images
└── visualize_color.py  # Inference and plotting for Color images
```

## 🛠️ Installation & Environment
1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/unet-denoising.git
   cd unet-denoising
   ```
2. **Install dependencies**:
   ```bash
   pip install torch torchvision numpy opencv-python matplotlib scikit-image tqdm
   ```

## 🚀 Usage

### 1. Data Preprocessing
Before training, generate image patches from your raw dataset (e.g., DIV2K) to improve I/O speed:
```bash
python preprocess.py
```
*Note: Update the `base_src` and `base_save` paths in the script to match your local directory.*

### 2. Training
To train the model on a fixed noise level (default $\sigma=25$):
* **For Grayscale**: `python train.py`
* **For RGB**: `python train_color.py`

Weights will be saved automatically in the `checkpoints/` or `checkpoints_color/` folder whenever the validation loss improves.

### 3. Testing & Evaluation
Evaluate the model's robustness against different noise intensities:
```bash
python test_color.py
```
This will output a table containing the Average PSNR and SSIM for $\sigma \in \{15, 25, 35, 50\}$.

### 4. Visualization
To see the visual restoration quality on specific images:
```bash
python visualize_color.py
```

## 📈 Methodology
### Architecture
The model utilizes a symmetric U-Net with:
* **Contracting Path**: Four levels of double convolutions and max-pooling to extract hierarchical features.
* **Expansive Path**: Transposed convolutions for upsampling.
* **Skip Connections**: Concatenation of encoder feature maps to decoder maps to preserve high-frequency spatial details.



### Loss Function
We utilize the **$L_1$ Loss** (Mean Absolute Error) as the objective function:
$$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} ||\hat{I}_i - I_{gt,i}||_1$$
$L_1$ is preferred over $L_2$ in denoising tasks as it is more robust to outliers and prevents over-smoothing of edges.

## 🎓 Author
**Youke Lai** 