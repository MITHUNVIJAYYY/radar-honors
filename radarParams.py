import numpy as np

# Physical constants
c = 3e8                      # Speed of light (m/s)
fc = 77.0e9                  # Carrier frequency (77 GHz)
wavelength = c / fc          # ~3.89 mm

# Chirp Profile Config (Long-Range Automotive)
fs = 10000e3                 # ADC sampling rate: 10 Msps
num_samples = 512            # Fast-time samples per chirp
num_chirps = 256             # Slow-time chirps per frame
slope = 15.0e12              # S = 15 MHz/us (Lower slope -> Longer max range)
T_c = 35.0e-6                # Shorter chirp cycle -> Higher v_max
bandwidth = slope * (num_samples / fs)  # Active bandwidth (~768 MHz)

# Antenna Array Specs (3 TX, 4 RX => 12 Virtual MIMO Channels)
num_rx = 4
num_tx = 3
num_virtual_rx = num_rx * num_tx
d_spacing = wavelength / 2   # Half-wavelength spacing

# Derived Performance Limits
d_res = c / (2 * (num_samples / fs) * slope)      # Range resolution (m)
max_range = (fs * c) / (2 * slope)                # Max range (m) -> 100 meters
v_res = wavelength / (2 * num_chirps * T_c)       # Velocity resolution (m/s)
max_velocity = wavelength / (4 * T_c)             # Max velocity (m/s) -> ~27.8 m/s (100 km/h)

# Axis Bins
range_bins = np.linspace(0, max_range, num_samples, endpoint=False)
velocity_bins = np.linspace(-max_velocity, max_velocity, num_chirps, endpoint=False)
angle_bins = np.arcsin(np.linspace(-1, 1, 64)) * (180 / np.pi)  # Azimuth angles in deg