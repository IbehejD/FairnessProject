from setuptools import setup, find_packages

about = {}
with open("FairnessProject/_version.py") as f:
    exec(f.read(), about)

setup(
    name="FairnessProject",
    version=about["__version__"],
    description="Project handling fairness in EAs",
    packages=find_packages(),
    install_requires=[],
    # Other metadata...
)
