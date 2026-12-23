"""Turn a video into a transcript, speakers, emotions, faces and an interactive page."""

__version__ = "0.2.2"

import os

# Notebooks such as Colab tell every program to draw with a plugin that only the notebook has.
# pyannote loads matplotlib, which would then refuse to start. Nothing here draws on screen.
os.environ["MPLBACKEND"] = "agg"
