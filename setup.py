"""Setup script for Cat vs Dog CNN Classifier package."""

from pathlib import Path

from setuptools import find_packages, setup

# Read README
readme_file = Path(__file__).parent / "README.md"
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()
else:
    long_description = "Cat vs Dog CNN Classifier using PyTorch"

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
if requirements_file.exists():
    with open(requirements_file, "r", encoding="utf-8") as f:
        requirements = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]
else:
    requirements = [
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "pillow>=10.0.0",
        "pyyaml>=6.0",
        "tensorboard>=2.15.0",
        "tqdm>=4.66.0",
    ]

setup(
    name="cnn-cat-dog-classifier",
    version="2.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Professional CNN-based Cat vs Dog image classifier using PyTorch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/cnn-cat-dog",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=23.0.0",
            "flake8>=6.0.0",
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cnn-train=scripts.train:main",
            "cnn-predict=scripts.inference:main",
            "cnn-gui=app.gui:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
