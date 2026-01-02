# Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting

Marcel Kollovieh, Marten Lienen, David Lüdke, Leo Schwinn, Stephan Günnemann


## Cross-Platform Compatibility

This project now supports **Windows, macOS, and Linux** platforms. The following improvements have been made:

### Platform Support
- **Linux** (x86-64): Full support with GPU acceleration
- **macOS** (Intel x86-64 and Apple Silicon ARM64): Full support, CPU-based operations
- **Windows** (x86-64): Full support with optional GPU acceleration

### Key Features
1. **Automatic GPU/CPU Detection**: PyKeOps automatically detects CUDA availability and falls back to CPU when needed
2. **Cross-Platform Path Handling**: Uses `pathlib` and `os.path` for consistent path operations across all platforms
3. **SLURM-Optional**: Works both in HPC cluster environments and local development environments
4. **Graceful Degradation**: If PyKeOps or CUDA extensions are unavailable, the system automatically falls back to CPU-based operations

### Platform-Specific Notes
- **Windows Users**: PyKeOps may have limited functionality on some Windows systems. The code will automatically fall back to CPU operations if needed.
- **macOS Users**: CUDA is not available on macOS. The code automatically uses CPU-based computations.
- **Linux Users**: Full GPU acceleration available if CUDA is properly installed.

## Installation

If you want to run our code, start by setting up the python environment.
We use [pixi](https://pixi.sh/) to easily set up reproducible environments based on conda packages.

**On Linux/macOS:**
```sh
curl -fsSL https://pixi.sh/install.sh | bash
```

**On Windows:**
```powershell
iwr -useb https://pixi.sh/install.ps1 | iex
```

Then run:

```sh
# Clone the repository
git clone https://github.com/marcelkollovieh/TSFlow.git

# Change into the repository
cd TSFlow

# Install and activate the environment
pixi shell
```

## Training

Start a training by running `train.py` with the your settings, for example
```sh
python bin/train_model.py -c configs_local/train_conditional.yaml
```

The results will be logged in `./logs`

## Citation

If you build upon this work, please cite our paper as follows.

```bibtex
@article{kollovieh2024flow,
  title = {Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting},
  author = {Kollovieh, Marcel and Lienen, Marten and L{\"u}dke, David and Schwinn, Leo and G{\"u}nnemann, Stephan},
  journal = {The Thirteenth International Conference on Learning Representations},
  shortjournal = {ICLR},
  year = {2025},
}
```