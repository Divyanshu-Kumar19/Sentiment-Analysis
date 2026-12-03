import sys


MINIMUM_PYTHON = (3, 13)


def main() -> None:
    if sys.version_info < MINIMUM_PYTHON:
        required = ".".join(map(str, MINIMUM_PYTHON))
        found = ".".join(map(str, sys.version_info[:3]))
        raise SystemExit(
            f"This project requires Python >= {required}; found Python {found}."
        )

    print("Development environment passes the Python version check.")


if __name__ == "__main__":
    main()
