<p align="center">
  <img height="150" alt="icon_crop" src="https://github.com/user-attachments/assets/411c3a29-7f62-4cd6-becc-90209ad80153" />
</p>

<h1 align="center">Simple Raw Picker</h1>

<p align="center">
  <a href ="https://recu3125.com/simplerawpicker/">Simple Raw Picker</a> is a fast, simple, free culling app for RAW files.<br>
</p>

<br><br>

<p align="center">
  <a href="https://ko-fi.com/K3K61KXALF">
    <img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="ko-fi" />
  </a>
</p>

### RAW previews

From the extracted folder or repository, install the dependencies and start the app.

```powershell
py -m pip install -r requirements.txt
py main.py
```

Windows x64 installs use the bundled FlashRaw build and start with a quarter-size preview on supported Bayer RAWs. Other platforms use the official FlashRaw package, and files without quarter-size support use a half-size preview. FlashRaw renders the full-resolution image on all platforms. RAW files that FlashRaw cannot decode display a load error.

[FlashRaw](https://github.com/ybouane/flashraw) is by Yassine Bouanane and the FlashRaw contributors and is available under MIT or Apache-2.0. The [bundled build and license notices](vendor/README.md) cover the modified FlashRaw wheel and the included Gantari font.

### Windows installer

Run `simple-raw-picker-setup.exe` to install the self-contained Windows x64 app. Setup uses the existing v1.0 installation identity and installs into the previously selected folder when upgrading. Installed component notices are in the `licenses` folder.

To build Setup, use a Windows x64 Python 3.13 environment and Inno Setup 6. Install the dependencies with `python -m pip install -r requirements.txt PySide6==6.12.0 PyInstaller==6.22.3`. Run `installer/build-windows.ps1` with `-Python` set to that environment's Python executable. It reads the release version from `main.py --version` and writes `simple-raw-picker-setup.exe` and the release ZIP to `dist/windows` by default.
