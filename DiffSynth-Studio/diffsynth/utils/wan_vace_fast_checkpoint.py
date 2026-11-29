import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()


def write_delta(path, base_path, parameters):
    """Store each tensor's exact byte differences from the run's initial weights."""
    with safe_open(base_path, framework="pt", device="cpu") as base:
        if set(base.keys()) != parameters.keys():
            raise ValueError("The VACE checkpoint and its base have different tensor names.")
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name, parameter in parameters.items():
                initial = base.get_tensor(name)
                if initial.shape != parameter.shape or initial.dtype != parameter.dtype:
                    raise ValueError(f"VACE tensor shape or dtype changed for {name}.")
                delta = np.bitwise_xor(_bytes(initial), _bytes(parameter))
                with archive.open(f"{name}.npy", "w", force_zip64=True) as entry:
                    np.lib.format.write_array(entry, delta, allow_pickle=False)


def load_delta(path, base_path):
    with safe_open(base_path, framework="pt", device="cpu") as base, np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(base.keys()):
            raise ValueError("The VACE checkpoint and its base have different tensor names.")
        restored = {}
        for name in base.keys():
            initial = base.get_tensor(name)
            data = _bytes(initial)
            delta = archive[name]
            if delta.shape != data.shape or delta.dtype != data.dtype:
                raise ValueError(f"Invalid VACE checkpoint tensor {name}.")
            value = torch.from_numpy(np.bitwise_xor(data, delta))
            restored[name] = value.view(initial.dtype).reshape(initial.shape)
    return restored


def save_safetensors(path, state, metadata=None):
    with NamedTemporaryFile(dir=path.parent, suffix=".incomplete", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        save_file(state, temporary, metadata=metadata)
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def write_snapshot(directory, step, samples, base, parameters, optimizer, configuration, *, master_weights=None):
    snapshot = directory / f"step-{step:06d}"
    if snapshot.exists():
        raise FileExistsError(snapshot)
    with TemporaryDirectory(dir=directory, prefix=".pending-") as temporary:
        pending = Path(temporary)
        write_delta(pending / "vace.delta.npz", base, parameters)
        state = {
            "step": step,
            "samples": samples,
            "optimizer": optimizer.state_dict(),
            "configuration": configuration,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }
        if master_weights is not None:
            state["fp32_master_weights"] = {name: param.detach() for name, param in master_weights.items()}
        torch.save(state, pending / "trainer-state.pt")
        pending.rename(snapshot)

    # The VACE checkpoint at every boundary remains available. Keep optimizer
    # state for the latest fully published snapshot.
    for old in directory.glob("step-*/trainer-state.pt"):
        if old.parent != snapshot:
            old.unlink()
    return snapshot


def load_snapshot(directory, base, parameters, optimizer, configuration, *, master_weights=None):
    snapshots = sorted(directory.glob("step-*/trainer-state.pt"))
    if not snapshots:
        raise FileNotFoundError(f"No resumable checkpoint found in {directory}.")
    file = snapshots[-1]
    state = torch.load(file, map_location="cpu", weights_only=True)
    if state["configuration"] != configuration:
        raise ValueError("The training configuration changed since the saved checkpoint.")
    weights = load_delta(file.parent / "vace.delta.npz", base)
    if weights.keys() != parameters.keys():
        raise ValueError("The VACE checkpoint does not match the model.")
    saved_masters = state.get("fp32_master_weights")
    if master_weights is not None and (saved_masters is None or saved_masters.keys() != master_weights.keys()):
        raise ValueError("The checkpoint is missing matching FP32 master weights.")
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(weights[name])
        if master_weights is not None:
            for name, param in master_weights.items():
                param.copy_(saved_masters[name])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"], state["samples"]


def main():
    parser = argparse.ArgumentParser(description="Restore a VACE delta checkpoint to a standalone Safetensors file.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base", type=Path, help="The base-vace.safetensors from the same run.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save_safetensors(args.output, load_delta(args.checkpoint, args.base))


if __name__ == "__main__":
    main()
