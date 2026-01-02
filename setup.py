from setuptools import setup, find_packages

setup(
    name="emwavesim",
    version="0.1.0",
    description="Educational 3D Electromagnetic Waves Simulator using FDTD",
    author="elmagsim",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "numba>=0.55.0",
        "pyvista>=0.37.0",
        "matplotlib>=3.5.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
        ],
    },
    python_requires=">=3.8",
)
