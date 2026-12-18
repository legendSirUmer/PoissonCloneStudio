# Poisson Clone Studio

Interactive image-compositing application and sparse linear solver benchmark suite for **2D Poisson Image Editing** ($\Delta f = \operatorname{div}\mathbf{v}$ with Dirichlet boundary conditions).

## Complete Module Architecture

| Module | Directory | Status & Capabilities |
| :--- | :--- | :--- |
| **1. Image Input & Masking** | `src/poisson_studio/input_masking/` | Image upload & EXIF normalization, 3 high-contrast procedural demo pairs, interactive HTML5 mask painting (brush, eraser, lasso, rectangle, ellipse, auto-box), binary mask import/export, morphological cleanup, drag-and-drop placement, 1px Dirichlet outer-border safety, naive copy-paste baseline |
| **2. Poisson Model & Sparse System** | `src/poisson_studio/poisson_model/` | Vectorized 5-point finite-difference discretization assembling symmetric positive-definite `scipy.sparse.csr_matrix` $A$ and RGB guidance vectors $b$ (*Importing Gradients* & *Mixing Gradients*), plus RGB image reconstruction |
| **3. Numerical Solvers** | `src/poisson_studio/solvers/` | Four from-scratch CSR iterative solvers accelerated via Numba JIT: **Jacobi**, **Gauss-Seidel**, **Successive Over-Relaxation (SOR)**, and **Conjugate Gradient (CG)** with wall-clock timing and `tracemalloc` peak RAM tracking |
| **4. Benchmarking & Visualization** | `src/poisson_studio/benchmarking/` | Automated multi-solver comparison on identical $Ax = b$, 9-point SOR $\omega$-sensitivity study, 5-scale mask-size scalability study, boundary seam error, gradient RMSE, PSNR, CSV/JSON export, and 180-DPI Matplotlib log-scale residual PNG export |
| **5. App Integration & AI Segmentation** | `streamlit_app.py`, `app_pages/`, `src/poisson_studio/ui/` | 4-page dark creative studio Streamlit UI with Streamlit Components v2 HTML5 canvases, interactive Plotly charts, **OpenCV GrabCut**, **Scikit-learn Spatial-Color GMM ML segmentation**, and optional **HuggingFace Segment Anything Model (SAM)** |

## Quickstart

```powershell
# Activate the isolated virtual environment
.\.venv\Scripts\Activate.ps1

# Launch the Streamlit application
streamlit run streamlit_app.py

# Run the complete automated test suite
pytest -v
```

### Optional Deep-Learning SAM Weights
OpenCV GrabCut and Scikit-learn Spatial-Color GMM segmentation run offline out-of-the-box. To enable optional HuggingFace Segment Anything (`facebook/sam-vit-base`) inside `.venv`:

```powershell
uv pip install --python .\.venv\Scripts\python.exe torch transformers
```
