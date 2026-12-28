"""Public bootstrap assets; all sources live in the Scripts project."""
import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://scripts-iitmed.vercel.app"


def public_url():
    value = os.environ.get("MED3DPIPELINE_PUBLIC_URL", os.environ.get("GEN3DMODEL_PUBLIC_URL", DEFAULT_URL)).rstrip("/")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("MED3DPIPELINE_PUBLIC_URL must be an HTTPS base URL")
    return value


def module_code():
    source = (ROOT / "extension/Med3DPipeline/Med3DPipeline.py").read_text(encoding="utf-8")
    return source.replace('BASE_URL = "' + DEFAULT_URL + '"', "BASE_URL = " + repr(public_url()), 1)


def installer_code():
    source = (ROOT / "extension/install.py").read_text(encoding="utf-8")
    return source.replace('BASE_URL = "' + DEFAULT_URL + '"', "BASE_URL = " + repr(public_url()), 1)


def extension_zip():
    """Package only distributable extension files, never caches or credentials."""
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED
    folder = ROOT / "extension"
    files = ("README.md", "install.py", "CMakeLists.txt", "Med3DPipeline/CMakeLists.txt",
             "Med3DPipeline/Med3DPipeline.py", "Med3DPipeline/Resources/Icons/Med3DPipeline.png")
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for relative in files:
            if relative == "Med3DPipeline/Med3DPipeline.py":
                data = module_code().encode("utf-8")
            elif relative == "install.py":
                data = installer_code().encode("utf-8")
            elif relative.endswith(".md") or relative.endswith(".txt"):
                data = (folder / relative).read_text(encoding="utf-8").replace(DEFAULT_URL, public_url()).encode("utf-8")
            else:
                data = (folder / relative).read_bytes()
            archive.writestr("Med3DPipeline-extension/" + relative, data)
    return output.getvalue()


def monitor_module_code():
    source = (ROOT / "extension/Med3DStudio/Med3DStudio.py").read_text(encoding="utf-8")
    return source.replace('BASE_URL = "' + DEFAULT_URL + '"', "BASE_URL = " + repr(public_url()), 1)


def monitor_installer_code():
    source = (ROOT / "extension/Med3DStudio/install.py").read_text(encoding="utf-8")
    return source.replace('BASE_URL = "' + DEFAULT_URL + '"', "BASE_URL = " + repr(public_url()), 1)


def monitor_extension_zip():
    """Build a fresh monitoring-extension ZIP from current source files."""
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED
    folder = ROOT / "extension/Med3DStudio"
    svg_icons = tuple(
        "Resources/Icons/" + path.name
        for path in sorted((folder / "Resources/Icons").glob("monitor_*.svg"))
    )
    files = ("CMakeLists.txt", "install.py", "Med3DStudio.py", "Resources/Icons/Med3DStudio.png") + svg_icons
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for relative in files:
            path = folder / relative
            if relative == "Med3DStudio.py":
                data = monitor_module_code().encode("utf-8")
            elif relative == "install.py":
                data = monitor_installer_code().encode("utf-8")
            elif relative.endswith(".png"):
                data = path.read_bytes()
            else:
                data = path.read_text(encoding="utf-8").encode("utf-8")
            archive.writestr("Med3DStudio/" + relative, data)
    return output.getvalue()
