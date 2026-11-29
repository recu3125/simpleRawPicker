# Bundled components

The Windows x64 wheel is a modified [FlashRaw](https://github.com/ybouane/flashraw) 0.5.3 build by Yassine Bouanane and the FlashRaw contributors. Simple Raw Picker adds `quarter-size` Bayer rendering and distributes it as `0.5.3+quarter.1` under the MIT option of FlashRaw's MIT or Apache-2.0 license. The wheel contains the upstream license texts, Rust dependency notices, and the Rust standard-library copyright report under its `.dist-info/licenses/` directory. The [dependency notices](flashraw-third-party-notices.txt) are also included here.

Gantari is distributed under the [SIL Open Font License 1.1](Gantari-OFL.txt).

## Rebuild the Windows x64 wheel

Use an x64 Windows environment with the MSVC build tools, Rust 1.100.1, and Python with maturin installed. Run from this repository's root in PowerShell.

```powershell
$vendor = (Resolve-Path vendor).Path
git clone https://github.com/ybouane/flashraw.git ..\flashraw-quarter-build
git -C ..\flashraw-quarter-build checkout 5901af3ec8c5348d7c4d0114e44d70fb1b8276f4
git -C ..\flashraw-quarter-build apply "$vendor\flashraw-quarter.diff"
$pythonCrate = '..\flashraw-quarter-build\crates\flashraw-python'
Copy-Item "$vendor\flashraw-third-party-notices.txt" "$pythonCrate\THIRD-PARTY-NOTICES.txt"
$rustSysroot = rustup run 1.100.1 rustc --print sysroot
Copy-Item "$rustSysroot\share\doc\rust\COPYRIGHT-library.html" "$pythonCrate\RUST-STDLIB-COPYRIGHT.html"
rustup run 1.100.1 maturin build --release --locked --manifest-path "$pythonCrate\Cargo.toml" --out $vendor
```
