from setuptools import setup, find_packages

setup(
    name="cortex-memory",
    version="0.4.0",
    description="Brain-inspired long-term memory system for AI companions",
    packages=find_packages(),
    python_requires=">=3.10",
    extras_require={
        "transformers": ["sentence-transformers>=2.0"],
        "fast": ["numpy>=1.20"],
    },
)
