# PyInstaller build recipe.
#   pyinstaller --noconfirm tscbr.spec                      -> dist/tscbr/        (folder, starts fastest)
#   TSCBR_ONEFILE=1 pyinstaller --noconfirm tscbr.spec      -> dist/tscbr.exe     (single file)
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

onefile = os.environ.get("TSCBR_ONEFILE") == "1"
icon = "tscbr/assets/tscbr.ico"

# Voice-activity model of faster-whisper, feature tables of onnx-asr (which also
# reads its own version from package metadata at import), and the CTranslate2
# libraries, which that package loads from its own folder by name.
datas = collect_data_files("faster_whisper") + collect_data_files("onnx_asr") + copy_metadata("onnx-asr")
datas += [("tscbr/assets/tscbr.ico", "tscbr/assets")]  # window icon
binaries = collect_dynamic_libs("ctranslate2")

# Never imported at run time; left out to keep the download small.
excludes = [
    "hf_xet", "sympy", "mpmath", "onnx", "torch", "scipy", "pandas", "matplotlib", "PIL", "IPython",
    "pytest", "setuptools", "pkg_resources", "pip", "wheel", "onnxruntime.tools", "onnxruntime.quantization",
    "onnxruntime.transformers", "onnxruntime.training", "tkinter.test", "lib2to3", "pydoc_data",
]

a = Analysis(["main.py"], datas=datas, binaries=binaries, excludes=excludes)
pyz = PYZ(a.pure)

if onefile:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="tscbr", console=False, upx=False, icon=icon)
else:
    exe = EXE(pyz, a.scripts, exclude_binaries=True, name="tscbr", console=False, upx=False, icon=icon)
    COLLECT(exe, a.binaries, a.datas, name="tscbr", upx=False)
