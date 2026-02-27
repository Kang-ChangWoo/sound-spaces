"""
Process MP3D sequences and capture all data types:
- Pinhole RGB, depth, semantic
- ERP RGB, depth, semantic  
- Audio (impulse responses)
- BEV (bird's eye view) images

This script iterates through sequences from the source directory and captures
all data at multiple positions for each complete sequence.
"""

import os
import shutil
import numpy as np
import quaternion
import habitat_sim
import habitat_sim.sim
from scipy.io import wavfile
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from functools import partial


# Configuration
SOURCE_DIR = "/file1/rvi/dataset/matterport/sound-spaces/data/scene_datasets/matterport/mp3d"
OUTPUT_BASE_DIR = "/home/rvi-lab/workspace/sound-spaces/dataset"
SOUND_SPACES_DIR = "/home/rvi-lab/workspace/sound-spaces"
CONFIG_FILE = "/home/rvi-lab/workspace/sound-spaces/data/scene_datasets/mp3d/mp3d.scene_dataset_config.json"

# Capture settings
NUM_POSITIONS_PER_SCENE = 100 # 400  # Number of random positions to capture per scene
NUM_ROTATIONS_PER_POSITION = 4  # Number of rotations (90 degrees each) per position
AUDIO_SAMPLE_RATE = 48000 # 48000

# Audio enhancement settings
AUDIO_VOLUME_GAIN = 2.0  # Volume multiplier (1.0 = normal, >1.0 = louder, <1.0 = quieter)
AUDIO_REVERB_RAY_COUNT = 20000  # Number of rays for reverb simulation (higher = more reverb detail, default ~500)
AMBISONIC_ORDERS = [1, 2, 3, 4]  # 1st through 4th order ambisonics

# Parallelization settings
NUM_WORKERS = 4  # None = use all available CPUs, or set to specific number (e.g., 4)
PARALLEL_SEQUENCES = True  # Enable parallel processing of sequences

# GPU settings
USE_GPU = True  # Enable GPU acceleration for rendering
GPU_DEVICE_ID = 0  # GPU device ID (0, 1, 2, etc.)


def get_required_files(scene_id):
    """Get list of required files for a scene."""
    return [
        f"{scene_id}.glb",
        f"{scene_id}.navmesh",
        f"{scene_id}_semantic.ply",
        f"{scene_id}.house"
    ]


def check_sequence_complete(source_dir, scene_id):
    """Check if sequence has all 4 required files."""
    scene_dir = os.path.join(source_dir, scene_id)
    if not os.path.isdir(scene_dir):
        return False, []
    
    required_files = get_required_files(scene_id)
    missing_files = []
    
    for filename in required_files:
        filepath = os.path.join(scene_dir, filename)
        if not os.path.exists(filepath):
            missing_files.append(filename)
    
    return len(missing_files) == 0, missing_files


def setup_simulator(scene_id, source_dir, dataset='mp3d'):
    """Setup simulator with all sensors (RGB, depth, semantic, audio)."""
    os.chdir(SOUND_SPACES_DIR)
    
    # Use absolute paths from source directory
    scene_glb_path = os.path.abspath(os.path.join(source_dir, scene_id, f"{scene_id}.glb"))
    scene_navmesh_path = os.path.abspath(os.path.join(source_dir, scene_id, f"{scene_id}.navmesh"))
    scene_semantic_path = os.path.abspath(os.path.join(source_dir, scene_id, f"{scene_id}_semantic.ply"))
    scene_house_path = os.path.abspath(os.path.join(source_dir, scene_id, f"{scene_id}.house"))
    
    # Verify files exist
    if not os.path.exists(scene_glb_path):
        raise FileNotFoundError(f"Scene GLB file not found: {scene_glb_path}")
    if not os.path.exists(scene_navmesh_path):
        raise FileNotFoundError(f"Navmesh file not found: {scene_navmesh_path}")
    if not os.path.exists(scene_semantic_path):
        raise FileNotFoundError(f"Semantic PLY file not found: {scene_semantic_path}")
    if not os.path.exists(scene_house_path):
        raise FileNotFoundError(f"House file not found: {scene_house_path}")
    
    # Create a config file in the source directory so path patterns resolve correctly
    import json
    source_config_path = os.path.join(source_dir, "mp3d.scene_dataset_config.json")
    
    # Copy or create config file in source directory if it doesn't exist
    if not os.path.exists(source_config_path):
        with open(CONFIG_FILE, 'r') as f:
            config_data = json.load(f)
        with open(source_config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
    
    backend_cfg = habitat_sim.SimulatorConfiguration()
    if dataset == 'mp3d':
        # Use relative path from source_dir - this matches the "*/*.glb" pattern in config
        # The config file is now in source_dir, so patterns resolve relative to it
        scene_relative_path = f"{scene_id}/{scene_id}.glb"
        backend_cfg.scene_id = scene_relative_path
        backend_cfg.scene_dataset_config_file = source_config_path
        navmesh_path = scene_navmesh_path
    else:
        backend_cfg.scene_id = f"data/scene_datasets/gibson/{scene_id}.glb"
        backend_cfg.scene_dataset_config_file = "data/scene_datasets/gibson/gibson_semantic.scene_dataset_config.json"
        navmesh_path = f"data/scene_datasets/gibson/{scene_id}.navmesh"
    
    backend_cfg.load_semantic_mesh = True
    backend_cfg.enable_physics = False
    backend_cfg.create_renderer = True
    backend_cfg.requires_textures = True
    
    # GPU is automatically used by habitat_sim if available
    # GPU accelerates: RGB rendering, depth rendering, semantic rendering
    # Audio ray tracing may also benefit from GPU acceleration
    # GPU device is set via CUDA_VISIBLE_DEVICES environment variable in main()
    
    # Pinhole RGB sensor
    rgb_sensor_spec = habitat_sim.CameraSensorSpec()
    rgb_sensor_spec.uuid = "rgb_sensor"
    rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_sensor_spec.resolution = [720, 1280] #[480, 640]
    rgb_sensor_spec.position = [0.0, 1.5, 0.0]
    rgb_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    
    # Pinhole depth sensor
    pinhole_depth_sensor_spec = habitat_sim.CameraSensorSpec()
    pinhole_depth_sensor_spec.uuid = "pinhole_depth_sensor"
    pinhole_depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
    pinhole_depth_sensor_spec.resolution = [720, 1280] 
    pinhole_depth_sensor_spec.position = [0.0, 1.5, 0.0]
    pinhole_depth_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    
    # Pinhole semantic sensor
    pinhole_semantic_sensor_spec = habitat_sim.CameraSensorSpec()
    pinhole_semantic_sensor_spec.uuid = "pinhole_semantic_sensor"
    pinhole_semantic_sensor_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
    pinhole_semantic_sensor_spec.resolution = [720, 1280] #[480, 640]
    pinhole_semantic_sensor_spec.position = [0.0, 1.5, 0.0]
    pinhole_semantic_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    
    # ERP RGB sensor
    erp_sensor_spec = habitat_sim.EquirectangularSensorSpec()
    erp_sensor_spec.uuid = "erp_sensor"
    erp_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    erp_sensor_spec.resolution = [512, 1024]
    erp_sensor_spec.position = [0.0, 1.5, 0.0]
    erp_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.EQUIRECTANGULAR
    
    # ERP depth sensor
    erp_depth_sensor_spec = habitat_sim.EquirectangularSensorSpec()
    erp_depth_sensor_spec.uuid = "erp_depth_sensor"
    erp_depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
    erp_depth_sensor_spec.resolution = [512, 1024]
    erp_depth_sensor_spec.position = [0.0, 1.5, 0.0]
    erp_depth_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.EQUIRECTANGULAR
    
    # ERP semantic sensor
    erp_semantic_sensor_spec = habitat_sim.EquirectangularSensorSpec()
    erp_semantic_sensor_spec.uuid = "erp_semantic_sensor"
    erp_semantic_sensor_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
    erp_semantic_sensor_spec.resolution = [512, 1024]
    erp_semantic_sensor_spec.position = [0.0, 1.5, 0.0]
    erp_semantic_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.EQUIRECTANGULAR
    
    # BEV (Bird's Eye View) sensor
    bev_sensor_spec = habitat_sim.CameraSensorSpec()
    bev_sensor_spec.uuid = "bev_sensor"
    bev_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    bev_sensor_spec.resolution = [512, 512]
    bev_sensor_spec.position = [0.0, 5.0, 0.0]
    bev_sensor_spec.orientation = [-np.pi / 2, 0.0, 0.0]
    bev_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
    bev_sensor_spec.orthoScale = 10.0
    
    # Create agent configuration
    agent_config = habitat_sim.AgentConfiguration()
    agent_config.sensor_specifications = [
        rgb_sensor_spec,
        pinhole_depth_sensor_spec,
        pinhole_semantic_sensor_spec,
        erp_sensor_spec,
        erp_depth_sensor_spec,
        erp_semantic_sensor_spec,
        bev_sensor_spec
    ]
    
    cfg = habitat_sim.Configuration(backend_cfg, [agent_config])
    sim = habitat_sim.Simulator(cfg)
    
    # Load navmesh
    if not sim.pathfinder.is_loaded:
        if os.path.exists(navmesh_path):
            success = sim.pathfinder.load_nav_mesh(navmesh_path)
            if not success or not sim.pathfinder.is_loaded:
                print(f"WARNING: Failed to load navmesh from {navmesh_path}")
        else:
            print(f"WARNING: Navmesh file not found: {navmesh_path}")
    
    # Setup binaural audio sensor
    audio_binaural_spec = habitat_sim.AudioSensorSpec()
    audio_binaural_spec.uuid = "audio_binaural"
    audio_binaural_spec.enableMaterials = True
    audio_binaural_spec.channelLayout.type = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
    audio_binaural_spec.channelLayout.channelCount = 2  # 2 channels for binaural (left/right ear)
    audio_binaural_spec.position = [0.0, 1.5, 0.0]
    audio_binaural_spec.acousticsConfig.sampleRate = AUDIO_SAMPLE_RATE
    audio_binaural_spec.acousticsConfig.indirect = True  # Enable reverb/indirect sound
    audio_binaural_spec.acousticsConfig.indirectRayCount = AUDIO_REVERB_RAY_COUNT  # More rays = more reverb detail
    audio_binaural_spec.acousticsConfig.temporalCoherence = True  # Better quality
    audio_binaural_spec.acousticsConfig.transmission = False  # Disable sound transmission through materials (better for spatial tracking)
    sim.add_sensor(audio_binaural_spec)

    # Setup ambisonic audio sensors (1st through 4th order)
    for order in AMBISONIC_ORDERS:
        ambi_spec = habitat_sim.AudioSensorSpec()
        ambi_spec.uuid = f"audio_ambi{order}"
        ambi_spec.enableMaterials = True
        ambi_spec.channelLayout.type = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Ambisonics
        ambi_spec.channelLayout.channelCount = (order + 1) ** 2
        ambi_spec.position = [0.0, 1.5, 0.0]
        ambi_spec.acousticsConfig.sampleRate = AUDIO_SAMPLE_RATE
        ambi_spec.acousticsConfig.indirect = True
        ambi_spec.acousticsConfig.indirectRayCount = AUDIO_REVERB_RAY_COUNT
        ambi_spec.acousticsConfig.temporalCoherence = True
        ambi_spec.acousticsConfig.transmission = False
        sim.add_sensor(ambi_spec)

    # Collect all audio sensors into a dict
    agent_sensors = sim.get_agent(0)._sensors
    audio_sensors = {"audio_binaural": agent_sensors["audio_binaural"]}
    for order in AMBISONIC_ORDERS:
        key = f"audio_ambi{order}"
        audio_sensors[key] = agent_sensors[key]

    # Set audio materials for all audio sensors
    for sensor in audio_sensors.values():
        sensor.setAudioMaterialsJSON("data/mp3d_material_config.json")

    return sim, audio_sensors


def move_agent_to_position(sim, position, rotation=None):
    """Move agent to a specific position."""
    agent = sim.get_agent(0)
    new_state = agent.get_state()
    new_state.position = np.array(position)
    if rotation is None:
        new_state.rotation = np.quaternion(1, 0, 0, 0)
    else:
        new_state.rotation = rotation
    new_state.sensor_states = {}
    agent.set_state(new_state, True)


def save_depth_image(depth, output_path):
    """Save depth as both normalized image and raw numpy array."""
    # Save as normalized image
    depth_max = depth.max()
    if depth_max > 0:
        depth_normalized = (depth / depth_max * 255).astype(np.uint8)
    else:
        depth_normalized = np.zeros_like(depth, dtype=np.uint8)
    depth_img = Image.fromarray(depth_normalized)
    depth_img.save(output_path.replace('.npy', '.png'))
    
    # Save as raw numpy array
    np.save(output_path, depth)


def save_semantic_image(semantic, output_path):
    """Save semantic as both image and raw numpy array."""
    # Save as image
    semantic_img = Image.fromarray(semantic.astype(np.uint8))
    semantic_img.save(output_path.replace('.npy', '.png'))
    
    # Save as raw numpy array
    np.save(output_path, semantic)


def save_waveform_visualization(audio_data, output_path, sr=AUDIO_SAMPLE_RATE, max_samples=48000):
    """Save waveform visualization of audio data."""
    # Use first channel if multi-channel
    if audio_data.ndim > 1:
        waveform = audio_data[0]
    else:
        waveform = audio_data
    
    # Limit samples for visualization (first second)
    samples_to_plot = min(len(waveform), max_samples)
    time_axis = np.arange(samples_to_plot) / sr
    
    plt.figure(figsize=(12, 4))
    plt.plot(time_axis, waveform[:samples_to_plot])
    plt.xlabel('Time (seconds)')
    plt.ylabel('Amplitude')
    plt.title(f'Audio Waveform (first {samples_to_plot/sr:.2f}s)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def capture_data_at_position(sim, audio_sensors, position, rotation, output_dir, step_idx):
    """Capture all data types at a specific position and rotation."""
    # Move agent to position
    move_agent_to_position(sim, position, rotation)
    
    # Get observations
    observations = sim.get_sensor_observations()
    
    # Create separate subdirectories for each data type
    pinhole_rgb_dir = os.path.join(output_dir, "pinhole_rgb")
    pinhole_depth_dir = os.path.join(output_dir, "pinhole_depth")
    pinhole_semantic_dir = os.path.join(output_dir, "pinhole_semantic")
    erp_rgb_dir = os.path.join(output_dir, "erp_rgb")
    erp_depth_dir = os.path.join(output_dir, "erp_depth")
    erp_semantic_dir = os.path.join(output_dir, "erp_semantic")
    bev_dir = os.path.join(output_dir, "bev")
    audio_wav_dir = os.path.join(output_dir, "audio_wav")
    audio_npy_dir = os.path.join(output_dir, "audio_npy")
    audio_waveform_dir = os.path.join(output_dir, "audio_waveform")

    # Ambisonic directories (per order)
    ambi_npy_dirs = {}
    ambi_wav_dirs = {}
    for order in AMBISONIC_ORDERS:
        ambi_npy_dirs[order] = os.path.join(output_dir, f"ambi{order}_npy")
        ambi_wav_dirs[order] = os.path.join(output_dir, f"ambi{order}_wav")

    # Create all directories
    all_dirs = [pinhole_rgb_dir, pinhole_depth_dir, pinhole_semantic_dir,
                erp_rgb_dir, erp_depth_dir, erp_semantic_dir,
                bev_dir, audio_wav_dir, audio_npy_dir, audio_waveform_dir]
    all_dirs.extend(ambi_npy_dirs.values())
    all_dirs.extend(ambi_wav_dirs.values())
    for dir_path in all_dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    # Save pinhole RGB (PNG only)
    pinhole_rgb = observations["rgb_sensor"]
    pinhole_img = Image.fromarray(pinhole_rgb)
    pinhole_img.save(f'{pinhole_rgb_dir}/pinhole_{step_idx:03d}.png')
    
    # Save pinhole depth (PNG and NPY separately)
    pinhole_depth = observations["pinhole_depth_sensor"]
    save_depth_image(pinhole_depth, f'{pinhole_depth_dir}/pinhole_depth_{step_idx:03d}.npy')
    
    # Save pinhole semantic (PNG and NPY separately)
    pinhole_semantic = observations["pinhole_semantic_sensor"]
    save_semantic_image(pinhole_semantic, f'{pinhole_semantic_dir}/pinhole_semantic_{step_idx:03d}.npy')
    
    # Save ERP RGB (PNG only)
    erp_rgb = observations["erp_sensor"]
    erp_img = Image.fromarray(erp_rgb)
    erp_img.save(f'{erp_rgb_dir}/erp_{step_idx:03d}.png')
    
    # Save ERP depth (PNG and NPY separately)
    erp_depth = observations["erp_depth_sensor"]
    save_depth_image(erp_depth, f'{erp_depth_dir}/erp_depth_{step_idx:03d}.npy')
    
    # Save ERP semantic (PNG and NPY separately)
    erp_semantic = observations["erp_semantic_sensor"]
    save_semantic_image(erp_semantic, f'{erp_semantic_dir}/erp_semantic_{step_idx:03d}.npy')
    
    # Save BEV image (PNG only)
    bev_rgb = observations["bev_sensor"]
    bev_img = Image.fromarray(bev_rgb)
    bev_img.save(f'{bev_dir}/bev_{step_idx:03d}.png')
    
    # Capture audio (set source at the same location as microphone/listener)
    # Microphone is at: position + [0, 1.5, 0] (agent position + 1.5m height)
    # Sound source is set to the same location
    source_pos = position + np.array([0, 1.5, 0])  # Same position as microphone
    for sensor in audio_sensors.values():
        sensor.setAudioSourceTransform(source_pos)
    audio_obs = sim.get_sensor_observations()

    # --- Binaural audio ---
    ir = np.array(audio_obs["audio_binaural"])

    # Apply volume gain to make sound louder
    ir_amplified = ir * AUDIO_VOLUME_GAIN

    # Normalize to prevent clipping (if gain makes it too loud)
    max_val = np.abs(ir_amplified).max()
    if max_val > 1.0:
        ir_amplified = ir_amplified / max_val

    # Save audio as WAV file (separate folder) - use amplified version
    wavfile.write(f'{audio_wav_dir}/audio_{step_idx:03d}.wav', AUDIO_SAMPLE_RATE, ir_amplified.T)

    # Save audio as numpy array (separate folder) - save both original and amplified
    np.save(f'{audio_npy_dir}/audio_{step_idx:03d}.npy', ir_amplified)
    np.save(f'{audio_npy_dir}/audio_{step_idx:03d}_original.npy', ir)  # Also save original

    # Save waveform visualization (separate folder) - use amplified version
    save_waveform_visualization(ir_amplified, f'{audio_waveform_dir}/audio_waveform_{step_idx:03d}.png', sr=AUDIO_SAMPLE_RATE)

    # --- Ambisonic audio (1st through 4th order) ---
    for order in AMBISONIC_ORDERS:
        key = f"audio_ambi{order}"
        ir_ambi = np.array(audio_obs[key])

        ir_ambi_amp = ir_ambi * AUDIO_VOLUME_GAIN
        m = np.abs(ir_ambi_amp).max()
        if m > 1.0:
            ir_ambi_amp = ir_ambi_amp / m

        # Save as numpy array (amplified + original)
        np.save(f'{ambi_npy_dirs[order]}/ambi{order}_{step_idx:03d}.npy', ir_ambi_amp)
        np.save(f'{ambi_npy_dirs[order]}/ambi{order}_{step_idx:03d}_original.npy', ir_ambi)

        # Save as WAV (all channels)
        wavfile.write(
            f'{ambi_wav_dirs[order]}/ambi{order}_{step_idx:03d}.wav',
            AUDIO_SAMPLE_RATE,
            ir_ambi_amp.T.astype(np.float32),
        )
    
    return {
        'position': position.tolist(),
        'rotation': [rotation.w, rotation.x, rotation.y, rotation.z],
        'step_idx': step_idx
    }


def process_sequence_wrapper(args):
    """
    Wrapper function for parallel processing of sequences.
    This must be at module level to be picklable for multiprocessing.
    
    Args:
        args: Tuple of (seq_idx, scene_id, worker_id, total_sequences, source_dir, output_dir)
    
    Returns:
        Tuple of (seq_idx, scene_id, status, error_message)
    """
    seq_idx, scene_id, worker_id, total_sequences, source_dir, output_dir = args
    
    # Assign GPU device to worker (round-robin if multiple GPUs)
    if USE_GPU:
        try:
            import subprocess
            result = subprocess.run(['nvidia-smi', '--list-gpus'], 
                                  capture_output=True, text=True, timeout=5)
            num_gpus = len(result.stdout.strip().split('\n')) if result.returncode == 0 else 1
            gpu_id = worker_id % num_gpus
            os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        except:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_DEVICE_ID)
    
    try:
        print(f"[Worker {worker_id}] Starting sequence {seq_idx}/{total_sequences}: {scene_id}")
        success = process_sequence(scene_id, source_dir, output_dir)
        if success:
            print(f"[Worker {worker_id}] ✓ Completed sequence {seq_idx}/{total_sequences}: {scene_id}")
            return (seq_idx, scene_id, 'success', None)
        else:
            print(f"[Worker {worker_id}] ✗ Skipped sequence {seq_idx}/{total_sequences}: {scene_id}")
            return (seq_idx, scene_id, 'skipped', None)
    except Exception as e:
        print(f"[Worker {worker_id}] ✗ Failed sequence {seq_idx}/{total_sequences}: {scene_id} - {e}")
        return (seq_idx, scene_id, 'failed', str(e))


def process_sequence(scene_id, source_dir, output_base_dir):
    """Process a single sequence and capture all data."""
    print(f"\n{'='*80}")
    print(f"Processing sequence: {scene_id}")
    print(f"{'='*80}")
    
    # Check if sequence is complete
    is_complete, missing_files = check_sequence_complete(source_dir, scene_id)
    if not is_complete:
        print(f"  ✗ Skipping {scene_id}: Missing files: {', '.join(missing_files)}")
        return False
    
    print(f"  ✓ Sequence complete, all files present")
    
    # Create output directory for this scene
    scene_output_dir = os.path.join(output_base_dir, scene_id)
    os.makedirs(scene_output_dir, exist_ok=True)
    
    # Setup simulator
    try:
        sim, audio_sensors = setup_simulator(scene_id, source_dir)
        print(f"  ✓ Simulator initialized (audio sensors: {list(audio_sensors.keys())})")
    except Exception as e:
        print(f"  ✗ Failed to initialize simulator: {e}")
        return False
    
    # Get random navigable points
    positions = []
    for _ in range(NUM_POSITIONS_PER_SCENE):
        pos = sim.pathfinder.get_random_navigable_point()
        positions.append(pos)
    
    print(f"  ✓ Selected {len(positions)} random positions")
    
    # Capture data at each position with multiple rotations
    step_idx = 0
    location_data = []
    
    for pos_idx, position in enumerate(positions):
        print(f"  [{scene_id}] Processing position {pos_idx+1}/{len(positions)}: {position}")
        
        for rot_idx in range(NUM_ROTATIONS_PER_POSITION):
            # Rotate 90 degrees each time
            rotation_angle_deg = rot_idx * 90
            rotation_angle_rad = np.deg2rad(rotation_angle_deg)
            rotation = quaternion.from_rotation_vector([0, rotation_angle_rad, 0])
            
            try:
                data_info = capture_data_at_position(
                    sim, audio_sensors, position, rotation,
                    scene_output_dir, step_idx
                )
                location_data.append(data_info)
                step_idx += 1
            except Exception as e:
                print(f"    ✗ Error capturing data at step {step_idx}: {e}")
                continue
    
    # Save location metadata
    import json
    location_file = os.path.join(scene_output_dir, "locations.json")
    with open(location_file, 'w') as f:
        json.dump(location_data, f, indent=2)
    
    print(f"  ✓ Captured {step_idx} data points")
    print(f"  ✓ Saved to: {scene_output_dir}")
    
    # Cleanup
    sim.close()
    
    return True


def main():
    """Main function to process all sequences."""
    # Configure GPU before processing
    if USE_GPU:
        # Set CUDA device for GPU acceleration
        # This helps habitat_sim use GPU for rendering
        os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_DEVICE_ID)
        print(f"[GPU] Configured for GPU device {GPU_DEVICE_ID}")
        print(f"[GPU] GPU will accelerate: RGB/depth/semantic rendering")
        print(f"[GPU] Note: Audio ray tracing may also benefit from GPU if supported")
    else:
        print(f"[GPU] GPU disabled, using CPU rendering")
    
    print("="*80)
    print("MP3D Sequence Data Capture")
    print("="*80)
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print(f"Positions per scene: {NUM_POSITIONS_PER_SCENE}")
    print(f"Rotations per position: {NUM_ROTATIONS_PER_POSITION}")
    print(f"GPU enabled: {USE_GPU} (Device ID: {GPU_DEVICE_ID})")
    print(f"Parallel processing: {PARALLEL_SEQUENCES} (Workers: {NUM_WORKERS if NUM_WORKERS else 'auto'})")
    print("="*80)
    
    # Check source directory
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory does not exist: {SOURCE_DIR}")
        return
    
    # Create output directory
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    # Copy config file
    config_dest = os.path.join(OUTPUT_BASE_DIR, "mp3d.scene_dataset_config.json")
    if os.path.exists(CONFIG_FILE):
        shutil.copy2(CONFIG_FILE, config_dest)
        print(f"✓ Copied config file to: {config_dest}")
    
    # Get all scene directories
    scene_dirs = [d for d in os.listdir(SOURCE_DIR) 
                  if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    print(f"\nFound {len(scene_dirs)} potential scene directories")
    
    # Process sequences (parallel or sequential)
    total_sequences = len(scene_dirs)
    scene_ids = sorted(scene_dirs)
    
    if PARALLEL_SEQUENCES and total_sequences > 1:
        # Parallel processing
        num_workers = NUM_WORKERS if NUM_WORKERS else min(cpu_count(), total_sequences)
        print(f"\nUsing {num_workers} parallel workers to process {total_sequences} sequences")
        
        # Check for multiple GPUs if GPU is enabled
        if USE_GPU:
            try:
                import subprocess
                result = subprocess.run(['nvidia-smi', '--list-gpus'], 
                                      capture_output=True, text=True, timeout=5)
                num_gpus = len(result.stdout.strip().split('\n')) if result.returncode == 0 else 1
                print(f"[GPU] Detected {num_gpus} GPU(s), workers will share GPU(s)")
            except:
                num_gpus = 1
                print(f"[GPU] Assuming 1 GPU available")
        print("="*80)
        
        # Create list of arguments for parallel processing
        # Format: (seq_idx, scene_id, worker_id, total_sequences, source_dir, output_dir)
        sequence_args = [(idx, scene_id, idx % num_workers, total_sequences, SOURCE_DIR, OUTPUT_BASE_DIR) 
                        for idx, scene_id in enumerate(scene_ids, 1)]
        
        # Process in parallel
        with Pool(processes=num_workers) as pool:
            results = pool.map(process_sequence_wrapper, sequence_args)
        
        # Count results
        successful = sum(1 for r in results if r[2] == 'success')
        skipped = sum(1 for r in results if r[2] == 'skipped')
        failed = sum(1 for r in results if r[2] == 'failed')
        
        # Print failed sequences
        failed_sequences = [r for r in results if r[2] == 'failed']
        if failed_sequences:
            print("\nFailed sequences:")
            for seq_idx, scene_id, status, error in failed_sequences:
                print(f"  {seq_idx}. {scene_id}: {error}")
    
    else:
        # Sequential processing (original)
        successful = 0
        failed = 0
        skipped = 0
        
        for seq_idx, scene_id in enumerate(scene_ids, 1):
            print(f"\n{'#'*80}")
            print(f"# Processing sequence {seq_idx}/{total_sequences}: {scene_id}")
            print(f"{'#'*80}")
            try:
                success = process_sequence(scene_id, SOURCE_DIR, OUTPUT_BASE_DIR)
                if success:
                    successful += 1
                    print(f"\n✓ Completed sequence {seq_idx}/{total_sequences}: {scene_id}")
                else:
                    skipped += 1
                    print(f"\n✗ Skipped sequence {seq_idx}/{total_sequences}: {scene_id}")
            except Exception as e:
                print(f"\n✗ Failed to process sequence {seq_idx}/{total_sequences}: {scene_id}")
                print(f"  Error: {e}")
                failed += 1
    
    # Summary
    print("\n" + "="*80)
    print("Processing Summary")
    print("="*80)
    print(f"  Successful: {successful}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(scene_dirs)}")
    print("="*80)


if __name__ == "__main__":
    main()
