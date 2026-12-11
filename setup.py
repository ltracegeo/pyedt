import setuptools
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setuptools.setup(
    name="pyedt",
    version="1.0.0",
    author="LTrace technologies",
    description="Euclidian Distance Transform functions for GPU and parallel CPU",
    packages=["pyedt"],
    url='https://pypi.org/project/pyedt/',
    install_requires=[
        'numba>=0.56.2',
        'numpy>=1.23.1',
        'tifffile>=2023.7.10',
    ],
    extras_require={
        'benchmark': ['matplotlib>=3.5.1', 'scipy>=1.8.1'],
        'test': ['pytest>=7.4.1', 'scipy>=1.8.1'],
    },
    python_requires='>=3.8',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Development Status :: 5 - Production/Stable',
    ],
    long_description=long_description,
    long_description_content_type='text/markdown; charset=UTF-8; variant=GFM',
    )
