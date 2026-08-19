import numpy as np
from radarParams import num_chirps, num_samples, num_rx, fs, slope, c, wavelength, T_c

class RealisticEnvironment:
    def __init__(self):
        # Target format: [Range (m), Velocity (m/s), Azimuth Angle (deg), RCS (linear power)]
        self.targets = np.array([
            [12.0,  -8.5, -15.0,  5.0],   # Oncoming motorcycle
            [28.0,  14.0,   0.0, 15.0],   # Leading SUV accelerating away
            [45.0,  -4.0,  12.0, 20.0],   # Oncoming truck
            [70.0,   0.0, -20.0,  2.0],   # Stationary road barrier/sign
            [18.0,   1.2,  25.0,  0.5],   # Pedestrian crossing
        ], dtype=float)
        
        self.frame_period = num_chirps * T_c

    def update_trajectories(self):
        """Propagate physical motion and cross-range displacement."""
        for target in self.targets:
            # Update radial range: R = R + v * dt
            target[0] += target[1] * self.frame_period
            
            # Boundary bounce logic for continuous loop testing
            if target[0] > 90.0:
                target[1] *= -1.0
            elif target[0] < 4.0:
                target[1] *= -1.0

    def get_adc_data(self):
        adc_data = np.zeros((num_chirps, num_samples, num_rx), dtype=np.complex64)
        t = np.arange(num_samples) / fs
        k = np.arange(num_chirps)

        for R_0, v, theta_deg, rcs in self.targets:
            theta_rad = np.deg2rad(theta_deg)
            # Swerling Rayleigh amplitude fluctuation per frame
            fluc_amp = np.sqrt(rcs * np.random.exponential(scale=1.0))

            for rx in range(num_rx):
                # Steering vector for uniform linear array
                rx_phase_shift = np.exp(1j * 2 * np.pi * 0.5 * rx * np.sin(theta_rad))
                
                for c_idx in k:
                    R_t = R_0 + v * (c_idx * T_c)
                    f_beat = 2 * slope * R_t / c
                    phase_fast = 2 * np.pi * f_beat * t
                    phase_doppler = 2 * np.pi * (2 * v * (c_idx * T_c) / wavelength)

                    signal = fluc_amp * rx_phase_shift * np.exp(1j * (phase_fast + phase_doppler))
                    adc_data[c_idx, :, rx] += signal

        # Add Complex Thermal Noise Floor (AWGN)
        noise = (np.random.normal(0, 0.2, adc_data.shape) + 
                 1j * np.random.normal(0, 0.2, adc_data.shape))
        
        self.update_trajectories()
        return adc_data + noise