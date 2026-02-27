"""
Test ambisonic audio capture on a single scene (one position).
Verifies that binaural + 1st–4th order ambisonics all work,
then convolves each IR with 3ms_sweep.wav.
"""

import os
import sys
import numpy as np
import quaternion
import habitat_sim
import habitat_sim.sim
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample

# Add this directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from process_sequences import (
    setup_simulator, move_agent_to_position,
    AUDIO_SAMPLE_RATE, AMBISONIC_ORDERS, AUDIO_VOLUME_GAIN,
    SOURCE_DIR, SOUND_SPACES_DIR,
)

SCENE_ID = "17DRP5sb8fy"
SWEEP_PATH = "/home/rvi-lab/workspace/backup/sound-spaces/soundsource/3ms_sweep.wav"
OUTPUT_DIR = "/home/rvi-lab/workspace/backup/sound-spaces/test_ambisonic_output"


def _ordinal(n):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def load_sweep(path, target_sr=AUDIO_SAMPLE_RATE):
    """Load sweep WAV and resample to target sample rate if needed."""
    sr, data = wavfile.read(path)
    data = data.astype(np.float64) / np.iinfo(data.dtype).max  # normalize
    if sr != target_sr:
        new_len = int(len(data) * target_sr / sr)
        data = resample(data, new_len)
    return data, target_sr


def convolve_ir(ir, source_signal):
    """Convolve multi-channel IR (channels, T) with mono source signal."""
    out = np.zeros((ir.shape[0], ir.shape[1] + len(source_signal) - 1))
    for ch in range(ir.shape[0]):
        out[ch] = fftconvolve(ir[ch], source_signal)
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load sweep
    sweep, sweep_sr = load_sweep(SWEEP_PATH)
    print(f"Sweep: {len(sweep)} samples @ {sweep_sr}Hz ({len(sweep)/sweep_sr*1000:.1f}ms)")

    # Setup simulator with all audio sensors
    print(f"\nInitializing simulator for scene: {SCENE_ID}")
    os.chdir(SOUND_SPACES_DIR)
    sim, audio_sensors = setup_simulator(SCENE_ID, SOURCE_DIR)
    print(f"Audio sensors: {list(audio_sensors.keys())}")

    # Pick one navigable point
    position = sim.pathfinder.get_random_navigable_point()
    rotation = quaternion.from_rotation_vector([0, 0, 0])
    print(f"\nPosition: {position}")

    # Move agent
    move_agent_to_position(sim, position, rotation)

    # Set source at same position as listener (co-located)
    source_pos = position + np.array([0, 1.5, 0])
    for sensor in audio_sensors.values():
        sensor.setAudioSourceTransform(source_pos)

    # Capture all sensors
    obs = sim.get_sensor_observations()

    print(f"\n{'='*60}")
    print(f"Audio IR Shapes")
    print(f"{'='*60}")

    all_ok = True

    # --- Binaural ---
    ir_bin = np.array(obs["audio_binaural"])
    print(f"  Binaural:        {ir_bin.shape}  (expected 2 channels)")
    if ir_bin.shape[0] != 2:
        print(f"    FAIL: expected 2 channels, got {ir_bin.shape[0]}")
        all_ok = False

    ir_bin_amp = ir_bin * AUDIO_VOLUME_GAIN
    m = np.abs(ir_bin_amp).max()
    if m > 1.0:
        ir_bin_amp = ir_bin_amp / m

    conv_bin = convolve_ir(ir_bin_amp, sweep)
    print(f"  Binaural+sweep:  {conv_bin.shape}")

    np.save(os.path.join(OUTPUT_DIR, "ir_binaural.npy"), ir_bin_amp)
    # Save as WAV (normalize to float32)
    conv_norm = conv_bin / (np.abs(conv_bin).max() + 1e-12)
    wavfile.write(
        os.path.join(OUTPUT_DIR, "convolved_binaural.wav"),
        AUDIO_SAMPLE_RATE,
        conv_norm.T.astype(np.float32),
    )

    # --- Ambisonics ---
    for order in AMBISONIC_ORDERS:
        key = f"audio_ambi{order}"
        ir_ambi = np.array(obs[key])
        expected_ch = (order + 1) ** 2
        status = "OK" if ir_ambi.shape[0] == expected_ch else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  Ambi {_ordinal(order):>4}:       {ir_ambi.shape}  (expected {expected_ch} ch)  [{status}]")

        ir_ambi_amp = ir_ambi * AUDIO_VOLUME_GAIN
        m = np.abs(ir_ambi_amp).max()
        if m > 1.0:
            ir_ambi_amp = ir_ambi_amp / m

        conv_ambi = convolve_ir(ir_ambi_amp, sweep)
        print(f"  Ambi {_ordinal(order):>4}+sweep: {conv_ambi.shape}")

        np.save(os.path.join(OUTPUT_DIR, f"ir_ambi{order}.npy"), ir_ambi_amp)
        np.save(os.path.join(OUTPUT_DIR, f"convolved_ambi{order}.npy"), conv_ambi)

    print(f"\n{'='*60}")
    if all_ok:
        print("ALL PASSED — binaural + ambisonics 1st–4th order work correctly.")
    else:
        print("SOME FAILED — check channel counts above.")
    print(f"Output saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")

    sim.close()


if __name__ == "__main__":
    main()
