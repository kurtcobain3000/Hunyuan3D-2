"""Free-cloud-only TRELLIS.2 bridge.

GitHub Actions runs only this lightweight client. All 3D inference is performed
by the public Hugging Face microsoft/TRELLIS.2 ZeroGPU Space.
"""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

SPACE = "microsoft/TRELLIS.2"


def make_client():
    """Connect to the public Space; authentication is optional."""
    from gradio_client import Client

    token = os.environ.get("HF_TOKEN", "").strip()
    parameters = inspect.signature(Client).parameters

    # gradio-client renamed hf_token to token in newer Gradio releases.
    if token and "token" in parameters:
        return Client(SPACE, token=token)
    if token and "hf_token" in parameters:
        return Client(SPACE, hf_token=token)
    return Client(SPACE)


def generate(args: argparse.Namespace) -> None:
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise SystemExit(
            f"Input image not found: {image_path}\n"
            "Commit the image to the repository or change the workflow image_path input."
        )

    from gradio_client import handle_file

    print(f"Connecting to Hugging Face Space: {SPACE}", flush=True)
    print("CLOUD-ONLY MODE: GitHub Actions does not run local AI/GPU inference.", flush=True)
    if os.environ.get("HF_TOKEN"):
        print("Using the optional HF_TOKEN secret for authenticated Space access.", flush=True)
    else:
        print("No HF_TOKEN secret supplied; connecting anonymously to the public Space.", flush=True)

    client = make_client()

    # These 15 inputs and defaults match the current public TRELLIS.2
    # /image_to_3d endpoint. Keep them in sync with the Space's app.py.
    print("Submitting image-to-3D request to Hugging Face ZeroGPU...", flush=True)
    image_job = client.submit(
        handle_file(str(image_path)),
        int(args.seed),
        args.resolution,
        7.5, 0.7, 12, 5.0,
        7.5, 0.5, 12, 3.0,
        1.0, 0.0, 12, 3.0,
        api_name="/image_to_3d",
    )

    print("Waiting for cloud generation. Free ZeroGPU may queue requests.", flush=True)
    state, _preview = image_job.result()

    print("Requesting cloud-side GLB extraction...", flush=True)
    glb_job = client.submit(
        state,
        int(args.decimation),
        int(args.texture_size),
        api_name="/extract_glb",
    )
    glb_path, _download_path = glb_job.result()

    if not glb_path:
        raise RuntimeError("TRELLIS.2 completed without returning a GLB file path.")

    source = Path(glb_path)
    if not source.is_file():
        raise RuntimeError(
            "Gradio returned a GLB path that was not downloaded locally: "
            f"{glb_path!r}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(source.read_bytes())

    if output.stat().st_size < 1024:
        raise RuntimeError("The generated GLB is unexpectedly small; refusing to upload it.")

    print(f"SUCCESS: cloud-generated GLB saved to {output} ({output.stat().st_size:,} bytes).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Free-cloud TRELLIS.2 generator")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="artifacts/character.glb")
    parser.add_argument("--resolution", choices=["512", "1024", "1536"], default="512")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decimation", type=int, default=200000)
    parser.add_argument("--texture-size", type=int, default=2048)
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
