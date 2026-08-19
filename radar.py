import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
from radarParams import num_samples, num_chirps, num_rx, range_bins, velocity_bins, angle_bins
from virtualenv import RealisticEnvironment

class AdvancedRadarDSP:
    def __init__(self):
        # Blackman-Harris windows for sidelobe suppression (-92 dB)
        self.r_win = np.blackman(num_samples).reshape(1, num_samples, 1)
        self.d_win = np.blackman(num_chirps).reshape(num_chirps, 1, 1)

    def process_cube(self, adc_data):
        # 1D Range FFT
        range_cube = np.fft.fft(adc_data * self.r_win, axis=1)
        # 2D Doppler FFT
        rd_cube = np.fft.fftshift(np.fft.fft(range_cube * self.d_win, axis=0), axes=0)
        return rd_cube

    def estimate_aoa(self, rd_cube, d_idx, r_idx, num_angles=64):
        """1D Spatial FFT over antenna array at detected peak (Doppler, Range)."""
        antenna_chirp = rd_cube[d_idx, r_idx, :]  # Shape: (num_rx,)
        angle_spectrum = np.fft.fftshift(np.fft.fft(antenna_chirp, n=num_angles))
        best_angle_idx = np.argmax(np.abs(angle_spectrum))
        return angle_bins[best_angle_idx]

    @staticmethod
    def cfar_2d_nms(rd_map_db, threshold_offset=15.0, neighborhood_size=7):
        """2D CFAR with Non-Maximum Suppression (NMS) to combine target clusters."""
        local_max = maximum_filter(rd_map_db, size=neighborhood_size) == rd_map_db
        noise_floor = np.median(rd_map_db)
        detection_mask = (rd_map_db > (noise_floor + threshold_offset)) & local_max
        d_indices, r_indices = np.where(detection_mask)
        return list(zip(d_indices, r_indices))


if __name__ == "__main__":
    env = RealisticEnvironment()
    dsp = AdvancedRadarDSP()

    plt.ion()
    fig, (ax_rd, ax_bev) = plt.subplots(1, 2, figsize=(14, 6))

    # Static plot bounds
    im_rd = ax_rd.imshow(
        np.zeros((num_chirps, num_samples)),
        extent=[range_bins[0], range_bins[-1], velocity_bins[0], velocity_bins[-1]],
        aspect='auto', origin='lower', cmap='turbo', vmin=20, vmax=90
    )
    fig.colorbar(im_rd, ax=ax_rd, label="Power (dB)")
    pts_rd, = ax_rd.plot([], [], 'kx', markersize=10, markeredgewidth=2)
    ax_rd.set_title("Range-Doppler Spectrum (High-Res)")
    ax_rd.set_xlabel("Range (m)")
    ax_rd.set_ylabel("Velocity (m/s)")
    ax_rd.grid(True, alpha=0.3)

    # Bird's-Eye-View (Cartesian X-Y map)
    pts_bev, = ax_bev.plot([], [], 'ro', markersize=8)
    ax_bev.set_xlim([-30, 30])
    ax_bev.set_ylim([0, 100])
    ax_bev.set_title("Cartesian Point Cloud (Bird's Eye View)")
    ax_bev.set_xlabel("Lateral Distance X (m)")
    ax_bev.set_ylabel("Longitudinal Range Y (m)")
    ax_bev.grid(True, alpha=0.3)

    print("Running Automotive Radar Engine (Close window to exit)...")
    try:
        while plt.fignum_exists(fig.number):
            adc_data = env.get_adc_data()
            rd_cube = dsp.process_cube(adc_data)
            
            # Non-coherent integration across RX channels
            rd_map_db = 10 * np.log10(np.mean(np.abs(rd_cube)**2, axis=2) + 1e-12)
            detections = dsp.cfar_2d_nms(rd_map_db, threshold_offset=18.0)

            # Spatial mapping
            det_r, det_v, det_x, det_y = [], [], [], []
            for d_idx, r_idx in detections:
                r = range_bins[r_idx]
                v = velocity_bins[d_idx]
                theta_deg = dsp.estimate_aoa(rd_cube, d_idx, r_idx)
                
                # Polar to Cartesian conversion
                theta_rad = np.deg2rad(theta_deg)
                x = r * np.sin(theta_rad)
                y = r * np.cos(theta_rad)

                det_r.append(r)
                det_v.append(v)
                det_x.append(x)
                det_y.append(y)

            # Live UI Refresh
            im_rd.set_data(rd_map_db)
            pts_rd.set_data(det_r, det_v)
            pts_bev.set_data(det_x, det_y)

            fig.canvas.draw_idle()
            plt.pause(0.02)

    except KeyboardInterrupt:
        pass

    plt.ioff()
    plt.show()