"""Compatibility entry point for existing smoke-training commands."""
from src.reply_transformer.config import EOS, WINDOW
from src.reply_transformer.data import examples
from src.reply_transformer.models import Decoder
from src.reply_transformer.training import main


if __name__ == "__main__":
    main()
