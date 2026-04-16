"""Small Python helpers used before the C++ extension is fully wired in."""


def describe_project() -> str:
    return (
        "ins_fusion_lab uses a 3D nominal-state scaffold with a lightweight "
        "vehicle ESKF shell, ready for pybind11 exposure and offline replay."
    )
