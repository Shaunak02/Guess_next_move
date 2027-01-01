# Guess next move

A Python CLI tool that takes a phone photo of a real chessboard, detects the board position, converts it to FEN, and suggests the best move using Stockfish.

Built as a hands-on learning project combining classical computer vision (OpenCV, homographies), deep learning (PyTorch/YOLO on Google Colab with local CPU inference), and `python-chess` / Stockfish integration.

## Project Structure

```text
chess-vision/
├── .venv/                  # Local virtual environment (ignored by git)
├── data/
│   ├── raw/                # Original phone photos (ignored by git)
│   └── outputs/            # Warped boards, debug images, saved H matrices
├── models/                 # Trained model weights downloaded from Colab
├── bin/                    # Local Stockfish binary (.exe on Windows)
├── notebooks/              # Google Colab training notebook(s)
├── src/
│   ├── __init__.py
│   ├── rectify.py          # Milestone 1: board detection & homography
│   ├── recognize.py        # Milestone 2: piece recognition
│   ├── fen.py              # Milestone 3: orientation, checks & FEN
│   ├── engine.py           # Milestone 4: Stockfish wrapper & arrow overlay
│   └── cli.py              # End-to-end CLI entry point
├── requirements.txt
└── README.md