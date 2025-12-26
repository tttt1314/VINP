#!/usr/bin/env python3
"""
VINP Interactive Speech Dereverberation Tool

A user-friendly CLI for the VINP dereverberation system.
Usage: python tools/interactive_dereverb.py
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from glob import glob

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import soundfile as sf
import toml
import inquirer
from tqdm import tqdm

from enhance_rir_avg import enhance_avg

# ============== Constants ==============

MODEL_CONFIGS = {
    'BiSpatialNet': {
        'display': 'BiSpatialNet (Mamba-based, GPU only)',
        'config': 'config/config_VINP_oSpatialNet.toml',
        'ckpt_dir': 'ckpt/VINP-oSpatialNet',
        'checkpoints': ['epoch24.tar', 'epoch25.tar', 'epoch28.tar'],
        'cpu_compatible': False
    },
    'TCN-SA': {
        'display': 'TCN-SA (CPU compatible)',
        'config': 'config/config_VINP_TCNSAS.toml',
        'ckpt_dir': 'ckpt/VINP-TCNSAS',
        'checkpoints': ['epoch114.tar', 'epoch116.tar', 'epoch120.tar'],
        'cpu_compatible': True
    }
}

DEFAULT_INPUT = './reverbed_audio'
DEFAULT_OUTPUT = './output_dereverb'
SUPPORTED_EXTENSIONS = ['.wav', '.flac']
REQUIRED_SAMPLE_RATE = 16000


# ============== Device Detection ==============

def detect_devices() -> List[Tuple[str, str]]:
    """
    Detect available CUDA devices and CPU.

    Returns:
        List of tuples (display_name, device_id)
    """
    devices = []

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            devices.append((f"cuda:{i} - {name}", f"cuda:{i}"))

    devices.append(("CPU (slower)", "cpu"))
    return devices


# ============== Audio Validation ==============

def validate_audio_file(file_path: str) -> Tuple[bool, str]:
    """
    Validate that a file is a valid audio file with correct format.

    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(file_path)

    if not path.exists():
        return False, "File does not exist"

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported format (need .wav or .flac)"

    try:
        # Use soundfile to check audio format (more compatible than torchaudio)
        info = sf.info(file_path)

        if info.samplerate != REQUIRED_SAMPLE_RATE:
            return False, f"Sample rate is {info.samplerate}Hz (need {REQUIRED_SAMPLE_RATE}Hz)"

        if info.channels != 1:
            return False, f"Has {info.channels} channels (need mono)"

        return True, ""
    except Exception as e:
        return False, f"Cannot read audio: {str(e)}"


def discover_audio_files(input_path: str) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Discover and validate audio files in the given path.

    Returns:
        Tuple of (valid_files, invalid_files_with_reasons)
    """
    path = Path(input_path)

    if path.is_file():
        valid, reason = validate_audio_file(str(path))
        if valid:
            return [str(path)], []
        else:
            return [], [(str(path), reason)]

    if not path.is_dir():
        return [], []

    # Find all audio files recursively
    all_files = []
    for ext in SUPPORTED_EXTENSIONS:
        all_files.extend(glob(f"{input_path}/**/*{ext}", recursive=True))
        all_files.extend(glob(f"{input_path}/**/*{ext.upper()}", recursive=True))

    valid_files = []
    invalid_files = []

    for f in sorted(all_files):
        valid, reason = validate_audio_file(f)
        if valid:
            valid_files.append(f)
        else:
            invalid_files.append((f, reason))

    return valid_files, invalid_files


def discover_checkpoints(model_type: str) -> Tuple[List[str], List[str]]:
    """
    Find available checkpoint files for the specified model type.

    Returns:
        Tuple of (available_paths, missing_names)
    """
    config = MODEL_CONFIGS[model_type]
    ckpt_dir = PROJECT_ROOT / config['ckpt_dir']

    available = []
    missing = []

    for ckpt_name in config['checkpoints']:
        ckpt_path = ckpt_dir / ckpt_name
        if ckpt_path.exists():
            available.append(str(ckpt_path))
        else:
            missing.append(ckpt_name)

    return available, missing


# ============== Interactive Prompts ==============

def print_banner():
    """Print the tool banner."""
    print("\n" + "=" * 50)
    print("  VINP Interactive Speech Dereverberation")
    print("=" * 50 + "\n")


def prompt_model_selection() -> Optional[str]:
    """Prompt user to select a model."""
    choices = [(cfg['display'], name) for name, cfg in MODEL_CONFIGS.items()]

    questions = [
        inquirer.List(
            'model',
            message="Select neural network model",
            choices=choices,
            default='BiSpatialNet'
        )
    ]

    answers = inquirer.prompt(questions)
    return answers['model'] if answers else None


def prompt_input_path() -> Optional[str]:
    """Prompt user for input audio path."""
    questions = [
        inquirer.Text(
            'input_path',
            message="Enter input path (file or directory)",
            default=DEFAULT_INPUT,
            validate=lambda _, x: len(x.strip()) > 0
        )
    ]

    answers = inquirer.prompt(questions)
    return answers['input_path'].strip() if answers else None


def prompt_output_path() -> Optional[str]:
    """Prompt user for output directory."""
    questions = [
        inquirer.Text(
            'output_path',
            message="Enter output directory",
            default=DEFAULT_OUTPUT
        )
    ]

    answers = inquirer.prompt(questions)
    return answers['output_path'].strip() if answers else None


def prompt_device_selection(devices: List[Tuple[str, str]]) -> Optional[str]:
    """Prompt user to select a processing device."""
    questions = [
        inquirer.List(
            'device',
            message="Select processing device",
            choices=devices,
            default=devices[0][1]  # First device (usually cuda:0)
        )
    ]

    answers = inquirer.prompt(questions)
    return answers['device'] if answers else None


def prompt_advanced_settings(model_type: str, available_ckpts: List[str]) -> Optional[Dict]:
    """Prompt for advanced settings if user wants them."""
    questions = [
        inquirer.Confirm(
            'advanced',
            message="Configure advanced settings?",
            default=False
        )
    ]

    answers = inquirer.prompt(questions)
    if not answers or not answers['advanced']:
        return {}

    # Advanced settings prompts
    advanced_questions = [
        inquirer.Text(
            'max_steps',
            message="Maximum EM iterations",
            default="100",
            validate=lambda _, x: x.isdigit() and 10 <= int(x) <= 500
        ),
        inquirer.Text(
            'ref_path',
            message="Reference clean speech path (optional, leave empty to skip)",
            default=""
        ),
        inquirer.Checkbox(
            'checkpoints',
            message="Select checkpoints to average",
            choices=[(os.path.basename(c), c) for c in available_ckpts],
            default=available_ckpts
        )
    ]

    advanced_answers = inquirer.prompt(advanced_questions)
    if not advanced_answers:
        return {}

    result = {
        'max_steps': int(advanced_answers['max_steps']),
        'ref_path': advanced_answers['ref_path'] if advanced_answers['ref_path'] else None,
        'checkpoints': advanced_answers['checkpoints'] if advanced_answers['checkpoints'] else available_ckpts
    }

    return result


def prompt_confirm(summary: str) -> bool:
    """Show summary and confirm proceeding."""
    print("\n" + "-" * 50)
    print("Configuration Summary:")
    print(summary)
    print("-" * 50 + "\n")

    questions = [
        inquirer.Confirm(
            'proceed',
            message="Proceed with dereverberation?",
            default=True
        )
    ]

    answers = inquirer.prompt(questions)
    return answers['proceed'] if answers else False


def run_interactive_prompts() -> Optional[Dict]:
    """
    Run the complete interactive prompt flow.

    Returns:
        Dictionary with all user selections, or None if cancelled
    """
    # Step 1: Model selection
    print("Step 1: Model Selection")
    model_type = prompt_model_selection()
    if not model_type:
        return None

    # Check for available checkpoints
    available_ckpts, missing_ckpts = discover_checkpoints(model_type)
    if not available_ckpts:
        print(f"\nError: No checkpoints found for {model_type}.")
        print(f"Expected location: {PROJECT_ROOT / MODEL_CONFIGS[model_type]['ckpt_dir']}")
        print("Please download the pretrained models. See README.md for instructions.")
        return None

    if missing_ckpts:
        print(f"\nWarning: Some checkpoints are missing: {', '.join(missing_ckpts)}")
        print(f"Proceeding with {len(available_ckpts)} available checkpoint(s).\n")

    # Step 2: Input path
    print("\nStep 2: Input Audio")
    input_path = prompt_input_path()
    if not input_path:
        return None

    # Validate input path
    input_path = os.path.expanduser(input_path)
    if not os.path.exists(input_path):
        print(f"\nError: Path does not exist: {input_path}")
        return None

    valid_files, invalid_files = discover_audio_files(input_path)

    if not valid_files:
        print(f"\nError: No valid audio files found in {input_path}")
        if invalid_files:
            print("Invalid files:")
            for f, reason in invalid_files[:5]:
                print(f"  - {os.path.basename(f)}: {reason}")
            if len(invalid_files) > 5:
                print(f"  ... and {len(invalid_files) - 5} more")
        print(f"\nVINP requires: .wav or .flac, 16kHz, mono")
        return None

    print(f"  Found {len(valid_files)} valid audio file(s)")
    if invalid_files:
        print(f"  ({len(invalid_files)} file(s) skipped due to format issues)")

    # Step 3: Output path
    print("\nStep 3: Output Directory")
    output_path = prompt_output_path()
    if not output_path:
        return None
    output_path = os.path.expanduser(output_path)

    # Step 4: Device selection
    print("\nStep 4: Device Selection")
    devices = detect_devices()
    device = prompt_device_selection(devices)
    if not device:
        return None

    # Check CPU compatibility
    if device == 'cpu' and not MODEL_CONFIGS[model_type]['cpu_compatible']:
        print(f"\nError: {model_type} requires GPU (uses CUDA-only Mamba operations).")
        print("Please select TCN-SA model for CPU inference, or use a compatible GPU.")
        return None

    # Step 5: Advanced settings
    print("\nStep 5: Advanced Settings")
    advanced = prompt_advanced_settings(model_type, available_ckpts)
    if advanced is None:
        return None

    # Build final options
    checkpoints = advanced.get('checkpoints', available_ckpts)

    options = {
        'model_type': model_type,
        'config_path': str(PROJECT_ROOT / MODEL_CONFIGS[model_type]['config']),
        'checkpoint_paths': checkpoints,
        'input_path': input_path,
        'valid_files': valid_files,
        'output_path': output_path,
        'device': device,
        'ref_path': advanced.get('ref_path'),
        'max_steps': advanced.get('max_steps')
    }

    # Build summary
    summary = f"""
  Model:       {model_type}
  Input:       {input_path} ({len(valid_files)} file(s))
  Output:      {output_path}
  Device:      {device}
  Checkpoints: {len(checkpoints)} (averaged)"""

    if options['ref_path']:
        summary += f"\n  Reference:   {options['ref_path']}"
    if options['max_steps']:
        summary += f"\n  Max EM steps: {options['max_steps']}"

    if not prompt_confirm(summary):
        return None

    return options


# ============== Inference Runner ==============

def run_inference(options: Dict) -> bool:
    """
    Execute the dereverberation inference with the selected options.

    Returns:
        True if successful, False otherwise
    """
    try:
        # Set precision
        torch.set_float32_matmul_precision("high")

        # Load config
        config = toml.load(options['config_path'])

        # Override max_steps if specified
        if options.get('max_steps'):
            config['EM_algo']['args']['max_steps'] = options['max_steps']

        # Create output directories
        os.makedirs(options['output_path'], exist_ok=True)
        os.makedirs(os.path.join(options['output_path'], 'normed'), exist_ok=True)
        os.makedirs(os.path.join(options['output_path'], 'rir'), exist_ok=True)

        # Save config copy
        with open(os.path.join(options['output_path'], 'config.toml'), 'w') as f:
            toml.dump(config, f)

        print("\nProcessing...")

        # Run inference
        enhance_avg(
            input_path=options['input_path'],
            output_path=options['output_path'],
            ref_path=options['ref_path'],
            device=options['device'],
            ckpt=options['checkpoint_paths'],
            **config
        )

        return True

    except Exception as e:
        print(f"\nError during inference: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_completion_summary(options: Dict):
    """Print completion message with output locations."""
    print("\n" + "=" * 50)
    print("  Dereverberation Complete!")
    print("=" * 50)
    print(f"\nResults saved to: {options['output_path']}")
    print(f"  - Dereverbed speech: {options['output_path']}/normed/")
    print(f"  - Estimated RIRs:    {options['output_path']}/rir/")
    print(f"  - Metadata:          {options['output_path']}/_metainfo.txt")
    print()


# ============== Main Entry Point ==============

def main():
    """Main entry point for the interactive CLI."""
    try:
        print_banner()

        # Check if inquirer is available
        try:
            import inquirer
        except ImportError:
            print("Error: inquirer package is not installed.")
            print("Install with: pip install inquirer")
            return 1

        # Run interactive prompts
        options = run_interactive_prompts()
        if options is None:
            print("\nOperation cancelled.")
            return 0

        # Run inference
        success = run_inference(options)

        if success:
            print_completion_summary(options)
            return 0
        else:
            print("\nDereverberation failed. See error above.")
            return 1

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        return 130
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
