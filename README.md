# Chess Vision

A Python CLI tool that takes a phone photo of a real chessboard, detects the board position, converts it to FEN, and suggests the best move using Stockfish.

Built as a hands-on learning project combining classical computer vision (OpenCV, homographies), deep learning (PyTorch/YOLO on Google Colab with local CPU inference), and `python-chess` / Stockfish integration.

## Project Structure

```text
chess-vision/
├── .venv/                  # Local virtual environment (ignored by git)
├── assets/                 # Sample output images for this README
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
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### Milestone 1: Board Detection & Rectification

Place test images inside `data/raw/` and run:

```powershell
python src/rectify.py
```

This detects the outer board quadrilateral, orders its corners, warps the image into a flat `800×800` top-down view, and overlays an 8×8 grid for visual verification.

![Warped board](assets/warped_debug.jpg)
![Grid overlay](assets/gridlines.jpg)

## Milestones

- [x] **Milestone 1:** Board detection, corner ordering, perspective warp, and 8×8 grid overlay (`src/rectify.py`)
- [ ] **Milestone 2:** Piece recognition (square classification or YOLO + homography projection)
- [ ] **Milestone 3:** Board orientation, sanity checks, and FEN generation
- [ ] **Milestone 4:** Stockfish integration and move arrow back-projection using $H^{-1}$
- [ ] **Milestone 5 (Optional):** Confidence flagging and lightweight UI