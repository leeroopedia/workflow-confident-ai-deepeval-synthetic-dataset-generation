"""Golden generation from documents and contexts."""

from src.generation.synthesizer_factory import create_synthesizer
from src.generation.golden_generator import generate_goldens_from_docs, generate_goldens_from_contexts

__all__ = ["create_synthesizer", "generate_goldens_from_docs", "generate_goldens_from_contexts"]
