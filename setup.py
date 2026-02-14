"""Package setup for the LLM Evaluation Framework."""

from setuptools import find_packages, setup

setup(
    name="llm-evaluation-framework",
    version="0.1.0",
    description="A Python framework for evaluating LLM applications across providers with configurable assertions",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pyyaml>=6.0",
        "jinja2>=3.1",
    ],
    extras_require={
        "openai": ["openai>=1.0"],
        "dev": [
            "pytest>=7.0",
            "pytest-asyncio>=0.21",
            "jsonschema>=4.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "llm-eval=scripts.run_eval:main",
        ],
    },
)
