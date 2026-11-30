"""Small logging base class: console + optional file, one logger per component."""
import logging
from pathlib import Path


class Logger:
    def __init__(self, module_name, log_file=None, level=logging.INFO):
        self.logger = logging.getLogger(module_name)
        if not self.logger.handlers:
            fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            console = logging.StreamHandler()
            console.setFormatter(fmt)
            self.logger.addHandler(console)
            if log_file:
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                fh = logging.FileHandler(log_file, encoding="utf-8")
                fh.setFormatter(fmt)
                self.logger.addHandler(fh)
            self.logger.setLevel(level)
            self.logger.propagate = False