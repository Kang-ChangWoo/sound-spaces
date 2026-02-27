import os
import quaternion

import habitat_sim
import habitat_sim.sim
import numpy as np
from scipy.io import wavfile


SAMPLE_RATE = 16000
AMBISONIC_ORDERS = [1, 2, 3, 4]
OUTPUT_DIR = "data"

backend_cfg = habitat_sim.SimulatorConfiguration()
backend_cfg.scene_id = "data/scene_datasets/mp3d/17DRP5sb8fy/17DRP5sb8fy.glb"
backend_cfg.scene_dataset_config_file = "data/scene_datasets/mp3d/mp3d.scene_dataset_config.json"
backend_cfg.load_semantic_mesh = True
backend_cfg.enable_physics = False

agent_cfg = habitat_sim.agent.AgentConfiguration()

cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
sim = habitat_sim.Simulator(cfg)

# --- Binaural audio sensor ---
binaural_spec = habitat_sim.AudioSensorSpec()
binaural_spec.uuid = "audio_binaural"
binaural_spec.enableMaterials = True  # make sure _semantic.ply file is in the scene folder
binaural_spec.channelLayout.type = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
binaural_spec.channelLayout.channelCount = 2
binaural_spec.position = [0.0, 1.5, 0.0]
binaural_spec.acousticsConfig.sampleRate = SAMPLE_RATE
binaural_spec.acousticsConfig.indirect = True
sim.add_sensor(binaural_spec)

# --- Ambisonic audio sensors (1st through 4th order) ---
for order in AMBISONIC_ORDERS:
    ambi_spec = habitat_sim.AudioSensorSpec()
    ambi_spec.uuid = f"audio_ambi{order}"
    ambi_spec.enableMaterials = True
    ambi_spec.channelLayout.type = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Ambisonics
    ambi_spec.channelLayout.channelCount = (order + 1) ** 2
    ambi_spec.position = [0.0, 1.5, 0.0]
    ambi_spec.acousticsConfig.sampleRate = SAMPLE_RATE
    ambi_spec.acousticsConfig.indirect = True
    sim.add_sensor(ambi_spec)

# Set audio materials for all audio sensors
agent_sensors = sim.get_agent(0)._sensors
source_pos = np.array([-8.56, 1.5, 0.50])
for name, sensor in agent_sensors.items():
    if name.startswith("audio_"):
        sensor.setAudioSourceTransform(source_pos)
        sensor.setAudioMaterialsJSON("data/mp3d_material_config.json")

# Move agent
agent = sim.get_agent(0)
new_state = agent.get_state()
new_state.position = np.array([-10.57, 0, -0.25])
new_state.sensor_states = {}
agent.set_state(new_state, True)

# Capture all observations
obs = sim.get_sensor_observations()

# Save binaural
ir_binaural = np.array(obs["audio_binaural"])
wavfile.write(os.path.join(OUTPUT_DIR, 'output_binaural.wav'), SAMPLE_RATE, ir_binaural.T)
np.save(os.path.join(OUTPUT_DIR, 'ir_binaural.npy'), ir_binaural)
print(f"Binaural: {ir_binaural.shape} (2 channels)")

# Save ambisonics
for order in AMBISONIC_ORDERS:
    key = f"audio_ambi{order}"
    ir_ambi = np.array(obs[key])
    expected_ch = (order + 1) ** 2
    wavfile.write(
        os.path.join(OUTPUT_DIR, f'output_ambi{order}.wav'),
        SAMPLE_RATE,
        ir_ambi.T.astype(np.float32),
    )
    np.save(os.path.join(OUTPUT_DIR, f'ir_ambi{order}.npy'), ir_ambi)
    print(f"Ambi order {order}: {ir_ambi.shape} (expected {expected_ch} channels)")

sim.close()
print(f"\nAll audio saved to: {OUTPUT_DIR}")

