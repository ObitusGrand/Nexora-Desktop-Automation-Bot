#!/usr/bin/env python
"""
NEXORA Server Startup Script
============================
Starts the FastAPI WebSocket server with proper environment setup.
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Verify Python 3.12+ is being used."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 12):
        print(f"✗ Python 3.12+ required, found {version.major}.{version.minor}")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True


def check_cuda():
    """Check if CUDA-enabled PyTorch is installed."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
            return True
        else:
            print("⚠ CUDA not available - performance will be significantly degraded")
            print("  Install with: pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio")
            return False
    except ImportError:
        print("✗ PyTorch not installed")
        return False


def setup_environment():
    """Set up environment variables and paths."""
    # Ensure we're in the project root
    project_root = Path(__file__).parent.absolute()
    os.chdir(project_root)

    # Add backend to Python path
    backend_path = project_root / "backend"
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(backend_path))

    # Load .env if exists
    env_file = project_root / ".env"
    if env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(env_file)
        print("✓ Loaded .env file")
    else:
        print("⚠ No .env file found - using defaults from .env.example")
        print("  Copy .env.example to .env and configure your settings")


def install_dependencies():
    """Install Python dependencies."""
    print("\nInstalling dependencies...")

    # First install PyTorch with CUDA
    print("  1. Installing PyTorch with CUDA 12.1...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install",
        "--index-url", "https://download.pytorch.org/whl/cu121",
        "torch", "torchvision", "torchaudio"
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ✗ PyTorch install failed: {result.stderr[:500]}")
        return False
    print("  ✓ PyTorch installed")

    # Then install other requirements
    print("  2. Installing other dependencies...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ✗ Requirements install failed: {result.stderr[:500]}")
        return False
    print("  ✓ All dependencies installed")

    return True


def create_data_dirs():
    """Create necessary data directories."""
    dirs = [
        "data/logs",
        "data/recordings",
        "data/cache",
        "data/vault",
        "weights",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Data directories created")


def run_server():
    """Run the FastAPI server."""
    print("\n" + "=" * 60)
    print("Starting NEXORA Server...")
    print("=" * 60)

    # Import and run main
    from backend.main import main
    main()


def main():
    """Main entry point."""
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              NEXORA Desktop Automation Agent                ║")
    print("║                    Server Startup                            ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # Check Python version
    if not check_python_version():
        sys.exit(1)

    # Setup environment
    setup_environment()

    # Create data directories
    create_data_dirs()

    # Check CUDA
    check_cuda()

    # Check if we should install dependencies
    if "--install-deps" in sys.argv:
        if not install_dependencies():
            sys.exit(1)

    # Run server
    try:
        run_server()
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
    except Exception as e:
        print(f"\n✗ Server error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()