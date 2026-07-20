from .builtin import BuiltinEmbedder

__all__ = ["BuiltinEmbedder"]

try:
    from .transformer import TransformerEmbedder
    __all__.append("TransformerEmbedder")
except ImportError:
    pass
