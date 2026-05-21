from setuptools import setup, find_packages

setup(
    name="ft-pipeline-automation",
    version="0.1.0",
    description="End-to-end fine-tuning pipeline for domain-specific LLMs",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=open("requirements.txt").read().splitlines(),
)