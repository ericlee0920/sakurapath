from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")

def _read_requirements(path: Path):
    reqs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            reqs.append(line)
    return reqs

setup(
    name="sakurapath",
    version="0.1.4",
    description="A single stop for single-cell spatial multiomics analysis.",
    long_description=README,
    long_description_content_type="text/markdown",
    author="Eric Lee",
    author_email="psylin223@gmail.com",
    url="https://github.com/ericlee0920/sakurapath",
    project_urls={
        "Documentation": "https://ericlee0920.github.io/sakurapath/",
        "Source": "https://github.com/ericlee0920/sakurapath",
        "Issues": "https://github.com/ericlee0920/sakurapath/issues",
    },
    packages=find_packages(include=["sakura*"]),
    python_requires=">=3.10",
    install_requires=_read_requirements(ROOT / "requirements.txt"),
    extras_require={
        "celltypist": ["celltypist"],
        "docs": _read_requirements(ROOT / "docs" / "requirements-docs.txt"),
    },
    license="GPL-3.0-or-later",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
    entry_points={},
)
