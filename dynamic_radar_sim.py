import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches

# =============================================================================
# 1. RADAR PARAMETERS & PROFILE ENGINE
# =============================================================================
class RadarProfile:
    def __init__(self, mode_name, slope_hz_s, fs_hz, ns_samples):
        self.mode_name = mode_name
        self.c = 3e8                  
        self.fc = 77e9                
        self.lambda_ = self.c / self.fc
        
        self.fs = fs_hz               
        self.slope = slope_hz_s       
        self.Ns = ns_samples          
        self.Nchirps = 64             
        
        self.ChirpTime = self.Ns / self.fs
        self.Bandwidth = self.slope * self.ChirpTime
        self.RangeResolution = self.c / (2 * self.Bandwidth)
        self.MaxRange = (self.c * self.fs) / (2 * self.slope)
        
        self.NumTX = 2
        self.NumRX = 4
        self.NumVirtual = self.NumTX * self.NumRX  
        self.d = self.lambda_ / 2                  
        
        self.RangeFFT = self.Ns
        self.AngleFFT = 128
        self.AngleAxis = np.linspace(-90, 90, self.AngleFFT)


PROFILE_SRR = RadarProfile("Short-Range (High Res)", slope_hz_s=99.98e12, fs_hz=10e6, ns_samples=256) # 15m
PROFILE_LRR = RadarProfile("Long-Range (Highway)", slope_hz_s=15e12, fs_hz=10e6, ns_samples=512)    # 100m


# =============================================================================
# 2. VEHICLE MODEL
# =============================================================================
class Vehicle:
    def __init__(self, vehicle_id, lane_x, start_y, speed_mps, rcs_dbsm):
        self.id = vehicle_id
        self.x = lane_x
        self.y = start_y
        self.vx = 0.0
        self.vy = speed_mps
        self.rcs = rcs_dbsm
        self.width = 2.0   
        self.length = 4.5
        self.history_x = []
        self.history_y = []

    @property
    def range(self):
        return np.sqrt(self.x**2 + self.y**2)

    @property
    def angle(self):
        return np.degrees(np.arctan2(self.x, self.y))

    @property
    def radial_velocity(self):
        if self.range == 0: return 0.0
        return (self.x * self.vx + self.y * self.vy) / self.range

    def update_position(self, dt=0.08, max_y=90):
        self.history_x.append(self.x)
        self.history_y.append(self.y)
        if len(self.history_x) > 8:
            self.history_x.pop(0)
            self.history_y.pop(0)

        self.y += self.vy * dt
        if self.y > max_y:
            self.y = 4.0
            self.history_x.clear()
            self.history_y.clear()


def create_traffic(num_vehicles=4):
    vehicles = []
    lanes = [-2.5, 2.5]
    for i in range(1, num_vehicles + 1):
        lane_x = lanes[i % len(lanes)]
        start_y = np.random.uniform(10, 80)
        speed = np.random.uniform(6.0, 14.0)
        rcs = np.random.uniform(18, 25)
        vehicles.append(Vehicle(i, lane_x, start_y, speed, rcs))
    return vehicles


# =============================================================================
# 3. CLEAN PEAK-FINDING DETECTOR
# =============================================================================
def extract_clean_point_cloud(profile, vehicles):
    t = np.arange(profile.Ns)[:, None, None] / profile.fs
    rx_cube = np.zeros((profile.Ns, profile.Nchirps, profile.NumVirtual), dtype=complex)
    
    for v in vehicles:
        R = v.range
        theta = np.radians(v.angle)
        V_radial = v.radial_velocity
        
        tau = 2 * R / profile.c
        fd = 2 * V_radial / profile.lambda_
        beat = np.exp(1j * 2 * np.pi * (profile.slope * tau * t + profile.fc * tau))
        amp = np.sqrt(10 ** (v.rcs / 10)) / (R ** 0.5)
        
        for ch in range(profile.NumVirtual):
            steering = 2 * np.pi * ch * profile.d * np.sin(theta) / profile.lambda_
            for chirp_idx in range(profile.Nchirps):
                doppler = 2 * np.pi * fd * chirp_idx * profile.ChirpTime
                rx_cube[:, chirp_idx, ch] += amp * beat[:, 0, 0] * np.exp(1j * (steering + doppler))

    # Add Noise
    rx_cube += (np.random.randn(*rx_cube.shape) + 1j * np.random.randn(*rx_cube.shape)) * 0.02
    
    # Range-Angle Processing
    win_r = np.hanning(profile.Ns)[:, None]
    r_fft = np.fft.fft(np.mean(rx_cube, axis=1) * win_r, n=profile.RangeFFT, axis=0)[:profile.RangeFFT // 2, :]
    
    win_a = np.hanning(profile.NumVirtual)[None, :]
    ra_map = np.fft.fftshift(np.fft.fft(r_fft * win_a, n=profile.AngleFFT, axis=1), axes=1)
    
    mag_db = 20 * np.log10(np.abs(ra_map) + 1e-6)
    
    # Adaptive Peak Detection (Threshold above local noise floor)
    noise_floor = np.median(mag_db) + 22.0  # Dynamic 22dB SNR threshold above noise floor
    peak_mask = mag_db > noise_floor
    
    r_axis = np.arange(profile.RangeFFT // 2) * profile.RangeResolution
    ang_axis = np.radians(profile.AngleAxis)
    
    AngGrid, RngGrid = np.meshgrid(ang_axis, r_axis)
    X_grid = RngGrid * np.sin(AngGrid)
    Y_grid = RngGrid * np.cos(AngGrid)
    
    return X_grid[peak_mask], Y_grid[peak_mask]


# =============================================================================
# 4. CLEAN & NEAT VISUALIZER
# =============================================================================
def run_neat_radar_sim():
    active_profile = PROFILE_LRR
    vehicles = create_traffic(num_vehicles=4)
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(7, 9))
    
    # Radar Point Cloud Detections (Bright Yellow Stars)
    pt_cloud_scatter = ax.scatter([], [], color='yellow', s=25, zorder=4, label='Radar Detections')
    
    bbox_patches = []
    text_labels = []
    trail_lines = []
    velocity_arrows = []

    # Road Overlay Styling
    ax.axvline(x=-5.0, color='#555555', linestyle='-', linewidth=2.5)
    ax.axvline(x=5.0, color='#555555', linestyle='-', linewidth=2.5)
    ax.axvline(x=0.0, color='#D4AC0D', linestyle='--', linewidth=1.5)

    ax.set_xlabel("Cross-Range / Lateral (m)", color='white', fontsize=10)
    ax.set_ylabel("Longitudinal Distance (m)", color='white', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, color='#222222', linestyle=':', alpha=0.6)

    def setup_view():
        ax.set_ylim([0, active_profile.MaxRange])
        ax.set_xlim([-10, 10])
        ax.set_title(f"Radar Target Tracking: {active_profile.mode_name}\n"
                     f"Max Range: {active_profile.MaxRange:.0f}m | Resolution: {active_profile.RangeResolution:.2f}m\n"
                     f"[Press 'S' for SRR | 'L' for LRR]", color='cyan', fontsize=10)

    setup_view()
    ax.legend(loc='upper right', facecolor='#111111', edgecolor='gray')

    def on_key_press(event):
        nonlocal active_profile
        if event.key.lower() == 's':
            active_profile = PROFILE_SRR
            setup_view()
        elif event.key.lower() == 'l':
            active_profile = PROFILE_LRR
            setup_view()

    fig.canvas.mpl_connect('key_press_event', on_key_press)

    def update(frame):
        nonlocal bbox_patches, text_labels, trail_lines, velocity_arrows

        for v in vehicles:
            v.update_position(dt=0.08, max_y=active_profile.MaxRange)

        # 1. Extract Clean Detections
        px, py = extract_clean_point_cloud(active_profile, vehicles)
        pt_cloud_scatter.set_offsets(np.column_stack([px, py]) if len(px) > 0 else np.empty((0, 2)))

        # 2. Clear Old Graphics
        for patch in bbox_patches: patch.remove()
        for txt in text_labels: txt.remove()
        for line in trail_lines: line.remove()
        for arrow in velocity_arrows: arrow.remove()
        bbox_patches.clear()
        text_labels.clear()
        trail_lines.clear()
        velocity_arrows.clear()

        # 3. Draw Clean Bounding Boxes & Tags
        visible_vehicles = [v for v in vehicles if v.y <= active_profile.MaxRange]
        for v in visible_vehicles:
            # Bounding Box
            rect = patches.Rectangle((v.x - v.width/2, v.y - v.length/2), v.width, v.length,
                                     linewidth=1.5, edgecolor='#00FFFF', facecolor='#00FFFF', alpha=0.2, zorder=3)
            ax.add_patch(rect)
            bbox_patches.append(rect)

            # Direction Arrow
            arrow = ax.arrow(v.x, v.y + v.length/2, 0, 2.5, head_width=0.5, head_length=0.7, fc='#00FF00', ec='#00FF00', zorder=5)
            velocity_arrows.append(arrow)

            # Motion Trail Line
            line, = ax.plot(v.history_x, v.history_y, color='#00FFFF', alpha=0.5, linewidth=1.2, zorder=2)
            trail_lines.append(line)

            # Data Tag
            txt = ax.text(v.x + 1.4, v.y, f"#{v.id} | {v.vy * 3.6:.0f} km/h", color='white', fontsize=8, fontweight='bold', zorder=6)
            text_labels.append(txt)

        return pt_cloud_scatter,

    anim = FuncAnimation(fig, update, frames=200, interval=50, blit=False)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    run_neat_radar_sim()