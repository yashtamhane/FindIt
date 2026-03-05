import os
import signal
import subprocess
import sys
import time
from pathlib import Path


BACKEND_PORT  = 8000
FRONTEND_PORT = 8501


def _find_executable(name: str) -> str:
    scripts_dir = Path(sys.executable).parent
    for candidate in [scripts_dir / name, scripts_dir / f"{name}.exe"]:
        if candidate.exists():
            return str(candidate)
    return name


def main() -> None:
    root = Path(__file__).parent
    os.chdir(root)

    uvicorn   = _find_executable("uvicorn")
    streamlit = _find_executable("streamlit")

    backend_cmd  = [uvicorn, "backend:app", "--host", "0.0.0.0", "--port", str(BACKEND_PORT)]
    frontend_cmd = [
        streamlit, "run", "app.py",
        "--server.port",     str(FRONTEND_PORT),
        "--server.address",  "0.0.0.0",
        "--server.headless", "true",
    ]

    print("Starting FindIt...")
    print(f"  Backend  → http://localhost:{BACKEND_PORT}")
    print(f"  Frontend → http://localhost:{FRONTEND_PORT}")
    print("Press Ctrl+C to stop.\n")

    backend = subprocess.Popen(backend_cmd)
    time.sleep(2)
    frontend = subprocess.Popen(frontend_cmd)

    def _shutdown(sig, frame):
        print("\nShutting down FindIt...")
        frontend.terminate()
        backend.terminate()
        try:
            frontend.wait(timeout=5)
            backend.wait(timeout=5)
        except subprocess.TimeoutExpired:
            frontend.kill()
            backend.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    while True:
        if backend.poll() is not None:
            print("Backend stopped unexpectedly.")
            frontend.terminate()
            sys.exit(1)
        if frontend.poll() is not None:
            print("Frontend stopped unexpectedly.")
            backend.terminate()
            sys.exit(1)
        time.sleep(1)


if __name__ == "__main__":
    main()
