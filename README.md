# EMWave-MultiLayer-Analysis System

**Electromagnetic Wave Multi-layer Medium Propagation & Analysis System**

An interactive desktop application for simulating electromagnetic wave propagation through multi-layer dielectric media. Built with Python, Tkinter, Matplotlib, and NumPy, this tool provides a comprehensive educational platform for studying reflection, transmission, and field distribution across stratified structures.

> Version: v1.0 | Author: KidWang-SJ | Educational Use Only

---

## Features

- **Multi-layer Structure Editor** — Intuitive table-based interface supporting arbitrary layer count, material presets (Vacuum, Air, Glass, Silicon, Germanium, Teflon, Alumina, Water, Copper, PEC), and user-defined custom media.
- **Transfer Matrix Method (TMM) Engine** — Computes reflection/transmission coefficients, absorption, standing wave ratio (SWR), and interface-level coefficients for both perpendicular and parallel polarizations.
- **Broadband Frequency Sweep** — Frequency-domain analysis with reflectance, transmittance, absorption, and SWR plots, plus Smith chart visualization.
- **Real-time 2D Animated Waveform** — Displays E-field and H-field amplitude envelopes and instantaneous waves across all layers, with k-vector arrows (kᵢ, kᵣ, kₜ) at each interface.
- **Interactive 3D View** — Rotatable, zoomable 3D media blocks with orthogonal E/H field visualization and synchronized animation.
- **One-click Total Internal Reflection & Brewster Angle** — Automatic parameter configuration for critical-angle and Brewster-angle conditions.
- **Bilingual Interface** — Full Chinese/English language switching for all UI elements.
- **Export Results** — Save computed results to text files.

---

## Screenshots

### Main Interface
![Main Interface](主界面.png)

### Spectrum Response & Smith Chart
![Spectrum Response](频谱响应.png)

### 2D Waveform Simulation
![2D Waveform](二维波形模拟.png)

### 3D View
![3D View](3D视图.png)

### Interface Coefficients
![Interface Coefficients](界面系数.png)

---

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
git clone https://github.com/KidWang-SJ/EMWave-MultiLayer-Analysis-System.git
cd EMWave-MultiLayer-Analysis-System
pip install -r requirements.txt
```

### Run

```bash
python em_wave_app.py
```

### Build Standalone EXE (Windows)

```bash
build_exe.bat
```

Or manually:

```bash
pyinstaller --onefile --windowed --name "EMWave-MultiLayer-Analysis-System" --hidden-import=matplotlib --hidden-import=tkinter --hidden-import=numpy --hidden-import=mpl_toolkits.mplot3d --collect-submodules=matplotlib em_wave_app.py
```

---

## Usage

1. Set layer parameters in the structure table (or use material presets).
2. Configure frequency, incident angle, and polarization.
3. Click **Calculate** to update all visualizations.
4. Explore results across 8 tabs: Spectrum, Structure, Waveform, 3D View, Interface Coefficients, Data Table, Help, and About.
5. Use the language selector to switch between Chinese and English.

---

## Dependencies

- Python 3.8+
- NumPy
- Matplotlib
- Tkinter (bundled with Python)

See `requirements.txt` for details.

---

## Project Structure

```
EMWave-MultiLayer-Analysis-System/
├── em_wave_app.py          # Main application source
├── requirements.txt        # Python dependencies
├── build_exe.bat           # PyInstaller build script
├── README.md               # This file
└── dist/
    └── EMWave-MultiLayer-Analysis-System.exe  # Pre-built executable
```

---

## Theory

This program uses the **Transfer Matrix Method (TMM)** to compute wave propagation through stratified media. Key capabilities:

- Complex permittivity modeling: εc = εr − jσ/(ωε₀)
- Lossy media (σ ≠ 0) and Perfect Electric Conductor (PEC)
- Total internal reflection with evanescent wave decay
- H-field amplitude scaled by free-space impedance η₀ ≈ 377 Ω for visualization
- Snell's law applied across all interfaces

---

## License

This project is released for **educational use only**.

---

## Contact

- GitHub: [KidWang-SJ](https://github.com/KidWang-SJ)
- Email: wsj1151947456@gmail.com

---

© 2025 KidWang-SJ. All Rights Reserved.
