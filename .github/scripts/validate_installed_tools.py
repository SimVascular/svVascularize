"""Run with python -I after installing the base wheel without dependencies."""

import subprocess
from pathlib import Path


def bundled_tool(root, name, candidates):
    # Runtime selectors also consider environment overrides and system tools.
    for candidate in candidates:
        path = Path(candidate).resolve()
        if path.is_relative_to(root) and path.is_file():
            return path
    raise FileNotFoundError(f"Missing packaged {name} under {root}")


def main():
    import svv
    from svv.utils.meshing.tetgen import get_packaged_tetgen_cli_path
    from svv.utils.remeshing.mmg import get_mmg_candidates
    from svv.utils.solvers.solver_0d import get_solver_0d_candidates

    root = Path(svv.__file__).resolve().parent
    tools = {
        name: get_mmg_candidates(name).candidates for name in ("mmg2d", "mmg3d", "mmgs")
    }
    tools["0D solver"] = get_solver_0d_candidates().candidates
    tetgen = get_packaged_tetgen_cli_path()
    tools["TetGen"] = [tetgen] if tetgen else []

    for name, candidates in tools.items():
        path = bundled_tool(root, name, candidates)
        result = subprocess.run([str(path), "-h"], timeout=10, capture_output=True)
        print(f"{path} -h exited with {result.returncode}", flush=True)
        # The solver treats -h as an input filename, and MMG returns 2 for help.
        if name == "TetGen" or result.returncode not in (0, 1, 2):
            result.check_returncode()


if __name__ == "__main__":
    main()
