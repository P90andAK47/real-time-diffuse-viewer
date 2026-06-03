import os
import subprocess
import sys
from pathlib import Path


SUPPORTED_EXTENSIONS = {".gltf", ".glb"}


def open_path(path):
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 - user-selected local file
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=False)
    else:
        subprocess.run(["xdg-open", path], check=False)


def find_gltf_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def choose_gltf_path(raw_path):
    path = Path(raw_path.strip().strip('"')).expanduser()

    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return path

    if path.is_dir():
        gltf_files = find_gltf_files(path)
        if not gltf_files:
            print("No .gltf or .glb files found in that directory.")
            return None

        if len(gltf_files) == 1:
            return gltf_files[0]

        print("Found multiple model files:")
        for index, file_path in enumerate(gltf_files, start=1):
            print(f"{index}. {file_path.name}")

        selection = input("Choose a file number to open: ").strip()
        if not selection.isdigit():
            print("Please enter a valid number.")
            return None

        index = int(selection) - 1
        if 0 <= index < len(gltf_files):
            return gltf_files[index]

        print("Selection is out of range.")
        return None

    print("Enter a valid .gltf/.glb file path or a directory containing one.")
    return None


def main():
    raw_path = input("Enter a .gltf/.glb file path or directory: ")
    gltf_path = choose_gltf_path(raw_path)

    if gltf_path is None:
        return

    print(f"Opening {gltf_path}")
    open_path(str(gltf_path))


if __name__ == "__main__":
    main()
