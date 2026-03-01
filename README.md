# 3DQALAS T1/T2 Mapping Tool

A Python-based tool for quantitative MRI mapping (T1, T2, PD) using the 3D-QALAS sequence, with GPU acceleration support for Apple Silicon (M1–M4) and NVIDIA GPUs.

## Overview

3D-QALAS (3D Quantification using an interleaved Look-Locker Acquisition Sequence with T2 preparation) acquires five image volumes in a single scan. This tool fits a physics-based signal model to each voxel to produce:

- **T1 map** (ms)
- **T2 map** (ms)
- **PD map** (Proton Density, arbitrary units)

## Requirements

- Python 3.9 or later
- Mac (Apple Silicon M1–M4, macOS 12.3+) or Windows 11 with NVIDIA GPU

## Installation

### Mac (Apple Silicon: M1 / M2 / M3 / M4)

```bash
pip install torch torchvision torchaudio
pip install nibabel numpy
```

### Windows 11 (NVIDIA GPU + CUDA)

First, check your CUDA version:
```
nvidia-smi
```

Then install the matching PyTorch build (example for CUDA 12.1):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install nibabel numpy
```

For other CUDA versions, see: https://pytorch.org/get-started/locally/

### CPU only (any platform)

```bash
pip install torch torchvision torchaudio
pip install nibabel numpy
```

The script automatically selects the best available device (MPS > CUDA > CPU).

## Usage

### Basic

```bash
python 3dqalas-metal.py input.nii.gz
```

Output files will be created in the current directory:
- `input_T1.nii.gz`
- `input_T2.nii.gz`
- `input_PD.nii.gz`

### With output prefix

```bash
python 3dqalas-metal.py input.nii.gz --output_prefix subject01
```

Produces:
- `subject01_input_T1.nii.gz`
- `subject01_input_T2.nii.gz`
- `subject01_input_PD.nii.gz`

## Input Data Format

- **Format**: NIfTI (.nii or .nii.gz), 4D volume
- **Volumes**: 5 phases from a 3D-QALAS acquisition
- **Expected shape**: (H, W, D, 5), e.g. 144 × 144 × 112 × 5
- Converted from DICOM using `dcm2niix` is recommended

## Sequence Parameters

Edit the `PARAMS` dictionary at the top of the script to match your scanner protocol (check the DICOM header or protocol sheet):

```python
PARAMS = {
    'tr':       5.72e-3,   # Repetition time within readout block [sec]
    'ti':       110e-3,    # Inversion time [sec]
    'td':       900e-3,    # Delay time between blocks [sec]
    'fa':       4.0,       # Flip angle [degrees]
    't2prep':   120e-3,    # T2 preparation duration (effective TE) [sec]
    'segments': 129        # Echo train length (segments per block)
}
```

These defaults are for a Siemens 3D-QALAS protocol. **Always verify against your own scanner settings.**

## Algorithm

The signal model implements a Look-Locker corrected Bloch equation simulation across 5 acquisition blocks:

1. Inversion pulse → Block 1 (inversion recovery readout)
2. Delay → Block 2 (readout)
3. Delay → T2 preparation → Block 3 (T2-weighted readout)
4. Delay → Block 4 (readout)
5. Delay → Block 5 (readout)

Parameters (T1, T2, M0) are estimated per voxel using gradient-based optimization (Adam optimizer) on the log-transformed parameter space.

## Dependencies

| Package  | Version  |
|----------|----------|
| PyTorch  | ≥ 2.0    |
| nibabel  | ≥ 4.0    |
| numpy    | ≥ 1.24   |

## License

MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you use this tool in your research, please cite the original 3D-QALAS paper:

> Kvernby S, et al. *Simultaneous three-dimensional myocardial T1 and T2 mapping in one breath hold with 3D-QALAS.* J Cardiovasc Magn Reson. 2014;16:102.

## Author

Hidenao Fukuyama, MD, PhD  
Kyoto University

