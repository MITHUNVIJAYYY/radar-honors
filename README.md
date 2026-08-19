# TI AWR2243 FMCW Radar Simulation & Real-Time DSP Pipeline

A modular Python simulation and signal processing framework emulating the Texas Instruments **AWR2243 (77 GHz)** automotive radar frontend. 

This project simulates raw baseband time-domain ADC data across multi-channel antenna arrays and processes it through a complete radar digital signal processing (DSP) pipeline to output real-time Range-Doppler heatmaps and Cartesian (Bird's-Eye-View) point clouds.

---

### Key Capabilities

* **Automotive Chirp Re-Engineering:** Configured for long-range automotive sensing with an unambiguous range of $100\text{ m}$, max velocity of $\pm 27.8\text{ m/s}$ ($\approx 100\text{ km/h}$), and high-resolution fast-time sampling ($10\text{ Msps}$).
* **Realistic Environment Simulation:** Generates multi-target dynamic scenes modeling Swerling-I RCS power fluctuations, inter-chirp Doppler phase progression, spatial antenna steering, and complex additive white Gaussian noise (AWGN).
* **Complete 3D FFT Signal Chain:**
  * **1D Range-FFT (Fast Time):** Resolves target distance via de-chirped beat frequencies with Blackman-Harris windowing.
  * **2D Doppler-FFT (Slow Time):** Extracts relative target velocities from inter-chirp phase evolution.
  * **3D Spatial AoA (Digital Beamforming):** Computes Azimuth Angle of Arrival across receiver channels.
* **Target Detection & Peak Clustering:** Implements 2D Constant False Alarm Rate (CFAR) detection integrated with Non-Maximum Suppression (NMS) to eliminate spectral leakage duplicates.
* **Live Dual-View Visualization:** Interactive real-time streaming showing synchronous Range-Doppler spectra alongside a top-down Cartesian ($X, Y$) vehicle tracking map.

---

### Project Structure

* `radarParams.py` — Hardware specifications, physical constants, chirp profiles, and axis resolution limits.
* `virtualenv.py` — Dynamic multi-target radar environment and raw ADC matrix generation engine.
* `radar.py` — Core DSP pipeline, 2D CFAR-NMS detection algorithm, coordinate transformations, and live interactive rendering.
