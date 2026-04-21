import os
import sys


def get_env(name: str, default=None):
    return os.environ.get(name, default)


def get_required_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Please source local_env.sh before running the project."
        )
    return value


def append_required_sys_path(env_name: str) -> str:
    path = get_required_env(env_name)
    if path not in sys.path:
        sys.path.append(path)
    return path
