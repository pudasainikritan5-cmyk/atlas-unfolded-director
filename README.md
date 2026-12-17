# Atlas Unfolded — CPU Auto-Director Engine

Modular `1080×1920 @ 60 fps` geography Shorts engine for **free Google Colab CPU**, built around the **A1–G4 Rulebook** and **M1–M14 Mistake Registry**.

## 1-Minute Upload to GitHub
1. Create a new empty repository on GitHub (e.g., `atlas-unfolded-director`).
2. Unzip `atlas-unfolded-director.zip` and upload all files/folders to the repo.

## 2-Cell Google Colab Usage
1. In Colab, clone your repo:
   ```python
   !git clone https://github.com/<YOUR_USERNAME>/atlas-unfolded-director.git
   %cd atlas-unfolded-director
   ```
2. Run **Cell 1** (`setup_colab.sh`) once per session.
3. Run **Cell 2**:
   - **Storyboard preview (instant):** `!python run_video.py --config configs/bir_tawil.json --mode preview`
   - **Fast draft (~1 min):** `!python run_video.py --config configs/bir_tawil.json --mode draft`
   - **Final 1080×1920 @ 60 fps (~4–6 min CPU):** `!python run_video.py --config configs/bir_tawil.json --mode final`

All finished videos auto-save to `/content/drive/MyDrive/AtlasUnfolded_Videos/` with an automatic **`F1–F8` PASS/FAIL QA report**.
