from setuptools import find_namespace_packages, setup

setup(
    name="mlops-mini-project",
    packages=find_namespace_packages(include=["src", "src.*"]),
    version="0.1.0",
    description="Sentiment analysis MLOps pipeline",
    author="Divyanshu Kumar",
    python_requires=">=3.13",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.13",
    ],
)
