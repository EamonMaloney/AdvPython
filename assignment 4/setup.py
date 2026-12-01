from setuptools import find_packages, setup

setup(
    name="matcher",
    version="0.1.0",
    description="Fuzzy name matching: exact, Jaccard, Levenshtein, and TF-IDF cosine scorers",
    packages=find_packages(exclude=["tests"]),
    python_requires=">=3.9",
    install_requires=[
        "scikit-learn",
        "numpy",
        "matplotlib",
        "python-Levenshtein",
    ],
    entry_points={
        "console_scripts": ["matcher=matcher.bin.main:main"],
    },
)