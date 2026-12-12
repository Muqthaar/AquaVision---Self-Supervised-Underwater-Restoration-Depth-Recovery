# AquaVision
### Underwater Image Restoration and Depth Estimation

AquaVision is a computer vision project that focuses on improving underwater image quality and estimating depth information from underwater scenes.

Underwater images often have poor visibility, colour distortion, reduced contrast, and loss of details. These conditions make image analysis challenging for computer vision systems.

This project explores two related tasks: underwater image restoration and depth estimation. It develops the two tasks independently before integrating their pretrained components into a shared multi-task architecture.

## Project Overview

Given an underwater RGB image, AquaVision produces:

- **Enhanced Image:** An RGB image with improved visual quality.
- **Predicted Depth Map:** A single-channel, normalized representation of scene depth.

The integrated architecture uses a shared ResNet18 encoder with two task-specific decoders:

1. Restoration decoder for enhanced image generation.
2. Depth decoder for normalized depth estimation.

The final integrated checkpoint uses weights from the independently trained restoration and depth models. Joint fine-tuning of the integrated model was not completed, so it should be considered a pretrained-weight integration rather than a fully jointly trained model.

## Datasets

The project uses two primary datasets for its main workflow.

### 1. EUVP — Underwater Image Restoration

The project uses the paired `underwater_dark` subset of the EUVP dataset.

It contains:
- `trainA/` — degraded underwater images.
- `trainB/` — corresponding enhanced target images.
- `test_samples/Inp/` — held-out underwater input images.
- `test_samples/GTr/` — corresponding ground-truth images.

Training pairs are matched by filename.

The verified training and validation split contains:

| Split | Number of pairs |
|---|---:|
| Training | 4,440 |
| Validation | 1,110 |

The held-out test samples are used separately for restoration evaluation.

### 2. Atlantis — Depth Estimation

Atlantis is used for the depth estimation task.

The dataset contains:
- `underwater/` — underwater scene images.
- `depth/` — corresponding grayscale depth maps.

Image and depth pairs are created by matching scene IDs. The notebook uses scene-grouped training, validation, and test splits to keep images from the same scene grouped together.

Depth maps are loaded as grayscale images and normalized to the range `[0, 1]`.

**Note:** The predicted depth values represent normalized depth information. They should not be interpreted as actual distances in metres.

Other datasets, including ULVStereo and SQUID, are explored in the notebook for research and inspection purposes. They are not required for the main EUVP and Atlantis inference workflow.

### Dataset Availability

Dataset files are not included in this repository because of their respective distribution and usage conditions.

To reproduce the experiments, obtain the datasets from their original sources and follow the applicable terms and conditions.

## Project Architecture

### Restoration Model

The restoration model uses:

- ResNet18 encoder.
- U-Net-like decoder.
- Bilinear upsampling.
- Skip connections.
- Three-channel RGB output.

The model produces an enhanced image with a resolution of `256 × 256 × 3`.

### Depth Estimation Model

The depth estimation model uses:

- ResNet18 encoder.
- Depth decoder.
- Bilinear upsampling.
- Skip connections.
- Single-channel output.

The output is a normalized depth map with a resolution of `256 × 256 × 1`.

### Integrated Multi-Task Model

The integrated model combines the two tasks using a shared encoder and separate decoders.

| Component | Initialization |
|---|---|
| Shared encoder | Restoration checkpoint |
| Restoration decoder | Restoration checkpoint |
| Depth decoder | Atlantis depth checkpoint |

Both outputs are generated from the same underwater RGB input.

The notebook also contains an exploratory multi-task training experiment. However, the final checkpoint used for integrated inference is a pretrained-weight integration, with joint training explicitly marked as incomplete.

## Repository Structure

The project is organized into separate directories for the notebook, model implementation, training, evaluation, experiments, and demonstration.

```text
AquaVision/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── Aquavision_Project.ipynb
│
├── src/
│   ├── datasets.py
│   ├── network.py
│   ├── losses.py
│   └── visualize.py
│
├── training/
│   ├── train.py
│   └── train_phase_a.py
│
├── evaluation/
│   ├── evaluate.py
│   └── evaluate_restoration.py
│
├── demo/
│   └── demo_app.py
│
├── utilities/
│   ├── inventory.py
│   ├── check_direction.py
│   └── make_local_subset.py
│
└── experiments/
    ├── sanity_check.py
    ├── overfit_depth.py
    └── overfit_restoration.py
```

The notebook contains the main experimental workflow, while the Python modules organize the model, dataset, training, evaluation, and demonstration code.

## Requirements and Environment

The primary development environment is **Google Colab**.

Recommended configuration:

- Python
- Google Colab
- GPU accelerator
- Google Drive for datasets, checkpoints, and experiment outputs

Main libraries:

- PyTorch
- Torchvision
- NumPy
- Pandas
- Pillow
- Matplotlib
- Scikit-learn
- tqdm
- Gradio

The notebook contains package installation and import cells. PyTorch and Torchvision versions should remain compatible with the Colab runtime.

## Running the Project

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd AquaVision
```

### 2. Install dependencies

Create and activate a virtual environment if running locally.

```bash
python -m venv venv
```

On Windows:

```powershell
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

For Google Colab, open the notebook and use the package installation cells provided in it.

### 3. Prepare Google Drive

The notebook expects the following project root:

```text
/content/drive/MyDrive/AquaVision
```

Mount Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

The expected dataset structure is:

```text
AquaVision/
│
├── ML-Project Datasets/
│   ├── EUVP/
│   │   └── Paired/
│   │       └── underwater_dark/
│   │           ├── trainA/
│   │           └── trainB/
│   │
│   └── Atlantis/
│       ├── underwater/
│       └── depth/
│
├── manifests/
├── splits/
├── checkpoints/
├── logs/
└── outputs/
```

Some folders and split files are generated by the notebook during execution.

The dataset paths in the notebook must point to the correct locations in Google Drive.

### 4. Check GPU availability

The main training sections use CUDA when configured and available.

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

The final integrated inference section explicitly uses the CPU.

### 5. Run the notebook

Open:

`notebooks/Aquavision_Project.ipynb`

Run the cells sequentially.

The notebook is stateful, meaning later sections depend on variables, model definitions, data loaders, and checkpoints created earlier.

The recommended workflow is:

1. EUVP dataset preparation and restoration training.
2. Atlantis dataset preparation and depth training.
3. Independent restoration and depth evaluation.
4. Multi-task architecture definition and pretrained-weight integration.
5. Integrated inference and image demonstration.

Running the complete workflow requires the relevant datasets and pretrained checkpoints.

## Pretrained Checkpoints

The integrated inference section depends on two independently trained model checkpoints.

### Required checkpoints

**Restoration:**

```text
checkpoints/restoration/continuation_epoch6_10/restoration_best.pth
```

This checkpoint comes from the restoration continuation training through Epoch 10. The best checkpoint is selected using validation loss.

**Depth estimation:**

```text
checkpoints/depth/depth_best.pth
```

This is the best checkpoint from the five-epoch Atlantis depth training.

### Integrated checkpoint

The integrated model is saved as:

```text
checkpoints/multitask/aquavision_multitask_pretrained_integration.pth
```

The independent restoration and depth checkpoints must be available before running the integration section that initializes the shared model.

Model checkpoint files are not included in this repository. They must be obtained separately from the project owner.

Keep the original independent checkpoints unchanged when conducting additional experiments.

## Training Configuration

The notebook uses the following configurations for its main training runs.

### Restoration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet18-based restoration model |
| Batch size | 4 |
| Learning rate | 0.0001 |
| Optimizer | AdamW for continuation training |
| Weight decay | 0.01 |
| Continuation training | Through Epoch 10 |
| Accelerator | CUDA where available |

Mixed precision is used for the CUDA continuation run.

### Depth Estimation

| Parameter | Configuration |
|---|---|
| Dataset | Atlantis |
| Architecture | ResNet18-based depth model |
| Batch size | 4 |
| Epochs | 5 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | L1 Loss |

## Evaluation

Restoration and depth estimation are evaluated separately because they measure different tasks.

### Restoration Metrics

- **PSNR (Peak Signal-to-Noise Ratio):** Measures reconstruction quality.
- **SSIM (Structural Similarity Index):** Measures structural similarity between images.

Evaluation uses the held-out EUVP test samples.

### Depth Estimation Metrics

- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **AbsRel (Absolute Relative Error)**
- **δ < 1.25**

Depth evaluation uses the Atlantis test split. Since the depth maps are normalized grayscale labels, these metrics are calculated in the normalized label space.

## Image Inference and Demonstration

The integrated inference workflow accepts an underwater RGB image and generates two outputs.

1. Enhanced RGB image.
2. Predicted normalized grayscale depth map.

The notebook also generates a colour visualization of the predicted depth map.

The outputs are saved under:

```text
AquaVision/outputs/demo/
```

A Gradio-based interface is included for interactive image demonstration. Run the relevant Gradio installation, import, and interface cells in the notebook to launch it in Google Colab.

## Important Notes

- Dataset files are intentionally excluded from the repository.
- Model checkpoints are not included.
- The integrated checkpoint is based on pretrained-weight integration; joint fine-tuning is not completed.
- Predicted depth maps represent normalized depth information, not metric distances.
- Additional datasets and stereo-related experiments in the notebook are exploratory and are not prerequisites for the main integrated inference workflow.
- Running the notebook from the beginning is recommended because several sections depend on earlier cell execution.
- Preserve the original independent checkpoints before performing further experiments.

## Troubleshooting

**Dataset or checkpoint not found**

Check that Google Drive is mounted and that the expected folder structure and file paths are correct.

**CUDA unavailable**

Select GPU under Google Colab's Runtime settings and check `torch.cuda.is_available()`.

**Checkpoint loading error**

Confirm that the correct architecture is defined and that the checkpoint corresponds to the expected model. Do not interchange independent and integrated checkpoints.

**Undefined variables or classes**

Restart the runtime and execute the notebook sequentially from the beginning.

**Insufficient Drive storage**

Training checkpoints, logs, manifests, and generated outputs are stored in Google Drive. Ensure sufficient storage is available before running training.

## Project Information

**Project:** AquaVision  
**Domain:** Computer Vision and Deep Learning  
**Tasks:** Underwater Image Restoration and Depth Estimation  
**Primary Environment:** Google Colab  
**Framework:** PyTorch