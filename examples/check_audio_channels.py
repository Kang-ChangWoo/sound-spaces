"""
Simple script to check if a WAV file has 2 channels (stereo/binaural).
Tries multiple methods to read WAV files.
"""

import sys
import os

# Try to import different audio libraries
try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    from scipy.io import wavfile
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import wave
    HAS_WAVE = True
except ImportError:
    HAS_WAVE = False


def check_wav_channels(wav_file_path):
    """
    Check the number of channels in a WAV file.
    Tries multiple methods to read the file.
    
    Args:
        wav_file_path: Path to the WAV file
    
    Returns:
        dict with channel information
    """
    # Check if file exists
    if not os.path.exists(wav_file_path):
        return {'error': f'File not found: {wav_file_path}'}
    
    # Calculate file size
    file_size_bytes = os.path.getsize(wav_file_path)
    file_size_mb = file_size_bytes / (1024 * 1024)
    
    # Try soundfile first (most robust)
    if HAS_SOUNDFILE:
        try:
            with sf.SoundFile(wav_file_path) as f:
                num_channels = f.channels
                sample_rate = f.samplerate
                num_frames = len(f)
                subtype = f.subtype
                format_name = f.format
                
            duration_seconds = num_frames / sample_rate
            
            result = {
                'file_path': wav_file_path,
                'sample_rate': sample_rate,
                'num_channels': num_channels,
                'num_frames': num_frames,
                'duration_seconds': duration_seconds,
                'subtype': subtype,
                'format': format_name,
                'file_size_bytes': file_size_bytes,
                'file_size_mb': file_size_mb,
                'method_used': 'soundfile'
            }
            
            # Determine audio type
            if num_channels == 1:
                result['audio_type'] = "Mono"
            elif num_channels == 2:
                result['audio_type'] = "Stereo/Binaural"
            else:
                result['audio_type'] = f"Multi-channel ({num_channels} channels)"
            
            result['has_2_channels'] = num_channels == 2
            return result
            
        except Exception as e:
            pass  # Try next method
    
    # Try scipy.io.wavfile
    if HAS_SCIPY:
        try:
            sample_rate, audio_data = wavfile.read(wav_file_path)
            
            # Get shape information
            if audio_data.ndim == 1:
                num_channels = 1
                num_frames = len(audio_data)
            else:
                # Shape is typically [frames, channels] or [channels, frames]
                if audio_data.shape[0] < audio_data.shape[1]:
                    num_channels = audio_data.shape[0]
                    num_frames = audio_data.shape[1]
                else:
                    num_channels = audio_data.shape[1]
                    num_frames = audio_data.shape[0]
            
            duration_seconds = num_frames / sample_rate
            
            result = {
                'file_path': wav_file_path,
                'sample_rate': sample_rate,
                'num_channels': num_channels,
                'num_frames': num_frames,
                'duration_seconds': duration_seconds,
                'shape': audio_data.shape,
                'dtype': str(audio_data.dtype),
                'file_size_bytes': file_size_bytes,
                'file_size_mb': file_size_mb,
                'method_used': 'scipy'
            }
            
            # Determine audio type
            if num_channels == 1:
                result['audio_type'] = "Mono"
            elif num_channels == 2:
                result['audio_type'] = "Stereo/Binaural"
            else:
                result['audio_type'] = f"Multi-channel ({num_channels} channels)"
            
            result['has_2_channels'] = num_channels == 2
            return result
            
        except Exception as e:
            pass  # Try next method
    
    # Try standard wave module
    if HAS_WAVE:
        try:
            with wave.open(wav_file_path, 'rb') as wav_file:
                num_channels = wav_file.getnchannels()
                sample_rate = wav_file.getframerate()
                sample_width = wav_file.getsampwidth()
                num_frames = wav_file.getnframes()
                comp_type = wav_file.getcomptype()
                comp_name = wav_file.getcompname()
            
            duration_seconds = num_frames / sample_rate
            
            result = {
                'file_path': wav_file_path,
                'sample_rate': sample_rate,
                'num_channels': num_channels,
                'num_frames': num_frames,
                'duration_seconds': duration_seconds,
                'sample_width': sample_width,
                'bits_per_sample': sample_width * 8,
                'compression_type': comp_type,
                'compression_name': comp_name,
                'file_size_bytes': file_size_bytes,
                'file_size_mb': file_size_mb,
                'method_used': 'wave'
            }
            
            # Determine audio type
            if num_channels == 1:
                result['audio_type'] = "Mono"
            elif num_channels == 2:
                result['audio_type'] = "Stereo/Binaural"
            else:
                result['audio_type'] = f"Multi-channel ({num_channels} channels)"
            
            result['has_2_channels'] = num_channels == 2
            return result
            
        except Exception as e:
            pass
    
    # Last resort: Parse WAV header manually
    try:
        with open(wav_file_path, 'rb') as f:
            # Read WAV header
            riff = f.read(4)
            if riff != b'RIFF':
                return {'error': 'Not a valid RIFF file'}
            
            file_size = int.from_bytes(f.read(4), 'little')
            wave_header = f.read(4)
            if wave_header != b'WAVE':
                return {'error': 'Not a valid WAVE file'}
            
            # Find fmt chunk
            fmt_found = False
            while True:
                chunk_id = f.read(4)
                if not chunk_id:
                    break
                chunk_size = int.from_bytes(f.read(4), 'little')
                
                if chunk_id == b'fmt ':
                    fmt_found = True
                    # Read format data
                    audio_format = int.from_bytes(f.read(2), 'little')
                    num_channels = int.from_bytes(f.read(2), 'little')
                    sample_rate = int.from_bytes(f.read(4), 'little')
                    byte_rate = int.from_bytes(f.read(4), 'little')
                    block_align = int.from_bytes(f.read(2), 'little')
                    bits_per_sample = int.from_bytes(f.read(2), 'little')
                    
                    # Skip rest of fmt chunk if needed
                    if chunk_size > 16:
                        f.read(chunk_size - 16)
                    break
                else:
                    # Skip this chunk
                    f.read(chunk_size)
            
            if not fmt_found:
                return {'error': 'Could not find fmt chunk in WAV file'}
            
            # Try to find data chunk to get frame count
            f.seek(0)
            data_found = False
            num_frames = 0
            while True:
                chunk_id = f.read(4)
                if not chunk_id:
                    break
                chunk_size = int.from_bytes(f.read(4), 'little')
                
                if chunk_id == b'data':
                    data_found = True
                    # Calculate frames: chunk_size is bytes, divide by bytes per frame
                    bytes_per_sample = bits_per_sample // 8
                    bytes_per_frame = num_channels * bytes_per_sample
                    num_frames = chunk_size // bytes_per_frame if bytes_per_frame > 0 else 0
                    break
                else:
                    f.read(chunk_size)
            
            duration_seconds = num_frames / sample_rate if num_frames > 0 else 0
            
            # Determine audio type
            if num_channels == 1:
                audio_type = "Mono"
            elif num_channels == 2:
                audio_type = "Stereo/Binaural"
            else:
                audio_type = f"Multi-channel ({num_channels} channels)"
            
            result = {
                'file_path': wav_file_path,
                'sample_rate': sample_rate,
                'num_channels': num_channels,
                'audio_type': audio_type,
                'num_frames': num_frames,
                'duration_seconds': duration_seconds,
                'bits_per_sample': bits_per_sample,
                'audio_format': audio_format,
                'file_size_bytes': file_size_bytes,
                'file_size_mb': file_size_mb,
                'method_used': 'manual_header_parsing',
                'has_2_channels': num_channels == 2
            }
            
            return result
            
    except Exception as e:
        return {'error': f'Error parsing WAV header: {str(e)}'}
    
    return {'error': 'Could not read WAV file with any available method. Try installing soundfile: pip install soundfile'}


def main():
    """Main function to check WAV file channels."""
    # Default file to check
    default_file = "/home/rvi-lab/workspace/sound-spaces/dataset/17DRP5sb8fy/audio_wav/audio_000.wav"
    
    # Get file path from command line argument or use default
    if len(sys.argv) > 1:
        wav_file = sys.argv[1]
    else:
        wav_file = default_file
    
    print("="*80)
    print("WAV File Channel Checker")
    print("="*80)
    print(f"Checking file: {wav_file}")
    print()
    
    result = check_wav_channels(wav_file)
    
    if 'error' in result:
        print(f"ERROR: {result['error']}")
        return
    
    # Print results
    print("File Information:")
    print(f"  File path: {result['file_path']}")
    print(f"  Sample rate: {result['sample_rate']} Hz")
    print(f"  Number of channels: {result['num_channels']}")
    print(f"  Audio type: {result['audio_type']}")
    print(f"  Number of frames: {result['num_frames']:,}")
    print(f"  Duration: {result['duration_seconds']:.3f} seconds")
    print(f"  File size: {result['file_size_mb']:.2f} MB ({result['file_size_bytes']:,} bytes)")
    if 'method_used' in result:
        print(f"  Method used: {result['method_used']}")
    if 'bits_per_sample' in result:
        print(f"  Bits per sample: {result['bits_per_sample']}")
    if 'subtype' in result:
        print(f"  Subtype: {result['subtype']}")
    if 'shape' in result:
        print(f"  Data shape: {result['shape']}")
        print(f"  Data type: {result['dtype']}")
    print()
    
    # Check result
    if result['has_2_channels']:
        print("✓ SUCCESS: File has 2 channels (Stereo/Binaural)")
    else:
        print(f"✗ WARNING: File has {result['num_channels']} channel(s), expected 2")
    
    print("="*80)


if __name__ == "__main__":
    main()
