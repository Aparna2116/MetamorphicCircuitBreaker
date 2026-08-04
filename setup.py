"""
MetamorphicTestingCircuitBreaker
=================================
A research implementation of:
  Base Paper: Class-adaptive oracle-free metamorphic test case prioritization
              framework for vision-based deep neural networks (UI-SumRank)
  Extension:  Metamorphic Circuit Breaker — a runtime reliability layer for
              detecting transform-brittleness in deployed vision models.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="metamorphic-circuit-breaker",
    version="0.1.0",
    author="Aparna2116 and contributors",
    description=(
        "Class-adaptive oracle-free metamorphic test case prioritization "
        "and runtime circuit breaker for vision DNNs"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Aparna2116/MetmorphicTestingCircuitBreaker",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    python_requires=">=3.9",
    install_requires=requirements,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={
        "console_scripts": [
            "run-cifar10=scripts.run_cifar10_experiment:main",
            "run-isic2019=scripts.run_isic2019_experiment:main",
            "run-circuit-breaker=scripts.run_circuit_breaker_demo:main",
            "run-comparison=scripts.run_comparison:main",
            "run-ablation=scripts.run_ablation:main",
            "generate-report=scripts.generate_report:main",
        ],
    },
)
