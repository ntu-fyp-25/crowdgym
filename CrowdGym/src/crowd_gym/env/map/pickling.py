from pathlib import Path
import pickle
from crowd_gym.env.map.plane import BasePlane


_ENV_SAVE_ROOT_PATH = Path("./_env_saves")


def save_planes_pickle(env_name: str, planes: list[BasePlane]):
    """Helper function to save the scenario as pickle."""
    _ENV_SAVE_ROOT_PATH.mkdir(parents=True, exist_ok=True)
    file_path = _ENV_SAVE_ROOT_PATH / f"{env_name}.pkl"

    with open(file_path, "wb") as f:
        pickle.dump({
            "planes": planes
        }, f)


def load_planes_pickle(env_name: str):
    """Helper function to load the scenario from pickle."""
    file_path = _ENV_SAVE_ROOT_PATH / f"{env_name}.pkl"

    with open(file_path, "rb") as f:
        loaded_data = pickle.load(f)
        planes = loaded_data["planes"]

        return planes