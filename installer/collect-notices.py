from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys


def keep_widget_runtime(payload):
    qt = payload / "_internal" / "PySide6"
    plugins = qt / "plugins"
    keep_plugins = {"platforms/qwindows.dll", "platforms/qoffscreen.dll", "styles/qmodernwindowsstyle.dll"}
    keep_libraries = {"qt6core.dll", "qt6gui.dll", "qt6network.dll", "qt6opengl.dll", "qt6widgets.dll"}
    if not (plugins / "platforms" / "qwindows.dll").is_file():
        raise RuntimeError("The generated payload is missing the Windows Qt platform plugin")
    for file in plugins.rglob("*.dll"):
        if file.relative_to(plugins).as_posix().lower() not in keep_plugins:
            file.unlink()
    for file in qt.glob("Qt6*.dll"):
        if file.name.lower() not in keep_libraries:
            file.unlink()
    (qt / "opengl32sw.dll").unlink(missing_ok=True)


def main():
    payload, inno = map(Path, sys.argv[1:])
    installer = Path(__file__).resolve().parent
    project = installer.parent
    keep_widget_runtime(payload)
    notices = payload / "licenses"
    notices.mkdir(exist_ok=True)
    for name in ("flashraw", "numpy", "Pillow", "piexif", "psutil", "PySide6-Essentials", "shiboken6", "PyInstaller"):
        package = distribution(name)
        destination = notices / name
        found = False
        for path in package.files or ():
            if not path.parts[0].endswith(".dist-info"):
                continue
            if "licenses" not in path.parts and not path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "COPYRIGHT")):
                continue
            file = destination.joinpath(*path.parts[1:])
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path.locate(), file)
            found = True
        if not found:
            raise RuntimeError(f"No license files found for {name} {package.version}")

    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", notices / "CPython-LICENSE.txt")
    shutil.copyfile(inno.parent / "license.txt", notices / "InnoSetup-LICENSE.txt")
    shutil.copyfile(project / "vendor" / "Gantari-OFL.txt", notices / "Gantari-OFL.txt")
    shutil.copyfile(project / "vendor" / "flashraw-quarter.diff", notices / "flashraw-quarter.diff")
    for file in (installer / "licenses").iterdir():
        shutil.copyfile(file, notices / file.name)


if __name__ == "__main__":
    main()
