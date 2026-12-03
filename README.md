# Cantaloupe flower detector

This project finds cantaloupe (melon) flowers in photos and draws boxes around them. It runs on:

1. **Your Windows laptop** in VS Code or Cursor (CPU only, using a small model)
2. **Google Colab**, with a free GPU and a stronger model
3. **Ubuntu**: first WSL, then an **OpenStack VM**, where it runs as a web service

Dataset: <https://www.kaggle.com/datasets/samirhossain2001/cantaloupe-flower-datasets> (MIT licence)

---

## 1. What is going on? (plain words)

**The data.** There are 628 photos, all 640×640 JPG, in `train/`, `valid/` and `test/`.
**There are no labels:** nobody has marked where the flowers are. Normal ("supervised")
machine learning needs labels to learn from, so we can't train a classic model straight away.

**Duplicates.** The uploader used Roboflow, which saved 2 or 3 flipped or greyscale copies of many
photos. A file named `IMG2022..._jpg.rf.abc123.jpg` is a copy of the original `IMG2022...`.
There are only **311 unique photos**.

**The trick: zero-shot detection.** Big models such as Google's **OWL-ViT / OWLv2** and
**Grounding DINO** were trained on millions of internet images with captions. You give them a
photo and some text, such as `"a yellow flower"`, and they draw boxes around anything matching
that text. They need no training on our data, hence "zero-shot".

**What the 5 Kaggle notebooks do** (written by the dataset owner, made for Kaggle GPUs):

| Notebook | What it does |
|---|---|
| `00_EDA` | Checks the images, finds the duplicate copies, makes a fair train/val/test split |
| `01_ZS_OWLv2` | Zero-shot detection with OWLv2 |
| `02_ZS_GDINO_b` | Zero-shot detection with Grounding DINO |
| `03_GDINO_SAM2.1` | Grounding DINO boxes, then SAM 2.1 cuts out the exact flower shape (segmentation) |
| `04` | Compares the models and keeps the boxes they agree on ("pseudo-labels") |

This folder is a **small, beginner version of notebooks 00 + 01**.

**Key terms**
- **Bounding box:** a rectangle `(xmin, ymin, xmax, ymax)` in pixels around one object.
- **Score / confidence:** how sure the model is (0–1). `--threshold` drops boxes below it.
- **NMS (non-maximum suppression):** when several boxes cover the same flower, keep the best one.
- **Pseudo-labels:** boxes made by a model rather than a human. They can later be used to
  train a fast detector such as YOLO (a possible next step).

---

## 2. Files

| File | What it is |
|---|---|
| `explore.py` | Looks at the data: counts, duplicates, sizes, and a sample image grid |
| `detect.py` | Runs the zero-shot detector and saves annotated images and CSV files |
| `app.py` | The detector as a web API (FastAPI): send a photo, get boxes back as JSON |
| `requirements.txt` | Python libraries |
| `setup_ubuntu.sh` | One-command setup for Ubuntu (WSL or OpenStack) |
| `colab.ipynb` | Run on Google Colab with a GPU |
| `data/` | Put the unzipped dataset here (contains `train/ valid/ test/`) |
| `outputs/` | Results appear here |

---

## 3. Run on Windows (VS Code / Cursor)

The virtual environment lives in `C:\venvs\cantaloupe`, outside Google Drive, so Drive doesn't
try to sync thousands of library files.

**One-time setup** (PowerShell):
```powershell
C:\Python311\python.exe -m venv C:\venvs\cantaloupe
C:\venvs\cantaloupe\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
C:\venvs\cantaloupe\Scripts\pip install -r requirements.txt
```

**In VS Code or Cursor:** open this `code` folder, press `Ctrl+Shift+P`, choose
**Python: Select Interpreter**, then **Enter interpreter path**, and enter
`C:\venvs\cantaloupe\Scripts\python.exe`. New terminals will then use it automatically.

**Get the data:** on the Kaggle page click **Download**, then unzip so you have
`data\Cantaloupe flower datasets\train\images\...` (or the train/valid/test folders straight in `data\`).

**Run:**
```powershell
python explore.py              # look at the data -> outputs\sample_grid.png
python detect.py --limit 10    # quick test on 10 photos (first run downloads the ~600 MB model)
python detect.py               # all 311 unique photos (~5-15 min on a laptop CPU)
```
Open `outputs\detections\` to see the boxes. `outputs\detections.csv` lists every box, and
`outputs\flower_counts.csv` gives the number of flowers per photo.

**Things to try:**
```powershell
python detect.py --limit 10 --threshold 0.2                   # stricter: fewer, surer boxes
python detect.py --limit 10 --prompts "a yellow flower" "a leaf"
```

**Web service locally:**
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```
Then open <http://127.0.0.1:8000/docs>, click **POST /detect**, then **Try it out**, and upload a photo.

---

## 4. Run on Google Colab (GPU, stronger model)

Open `colab.ipynb` from Google Drive in Colab, then set **Runtime → Change runtime type → T4 GPU**,
and run the cells in order. It uses OWLv2, the same model as Kaggle notebook 01.

---

## 5. Run on Ubuntu: WSL first, then OpenStack

### 5a. Practice in WSL (same as the VM, but on your laptop)
Open Ubuntu (type `wsl` in PowerShell). The Windows folder `D:\lsbu\FIT_CW1` is `/mnt/d/lsbu/FIT_CW1` inside Ubuntu.
```bash
cd /mnt/d/lsbu/FIT_CW1
bash setup_ubuntu.sh                      # only once; asks for your Ubuntu password
source ~/venvs/cantaloupe/bin/activate    # every new terminal
python explore.py
python detect.py --limit 5
uvicorn app:app --host 0.0.0.0 --port 8000
```
Test from **Windows**: open <http://127.0.0.1:8000/docs>. Use `127.0.0.1`, not `localhost`: if
another Windows program already uses that port, `localhost` may reach that program instead of WSL.

### 5b. OpenStack VM
1. **Create the VM** in the OpenStack dashboard (Horizon): Ubuntu 22.04/24.04 image, at least
   **2 vCPU / 4 GB RAM / 20 GB disk**, your SSH key pair, and a floating IP.
2. **Security group:** add ingress rules for **TCP 22** (SSH) and **TCP 8000** (the API).
3. **Copy the code** from WSL (no need to copy `data/` or `outputs/`):
   ```bash
   scp -i ~/.ssh/yourkey.pem -r app.py detect.py explore.py requirements.txt setup_ubuntu.sh ubuntu@<FLOATING_IP>:~/cantaloupe/
   ```
   (Create the folder first: `ssh -i ~/.ssh/yourkey.pem ubuntu@<FLOATING_IP> mkdir -p cantaloupe`)
4. **On the VM:**
   ```bash
   ssh -i ~/.ssh/yourkey.pem ubuntu@<FLOATING_IP>
   cd ~/cantaloupe && bash setup_ubuntu.sh
   source ~/venvs/cantaloupe/bin/activate
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
5. **Test from your laptop (WSL):**
   ```bash
   curl http://<FLOATING_IP>:8000/
   curl -F "file=@data/Cantaloupe flower datasets/test/images/<any>.jpg" http://<FLOATING_IP>:8000/detect
   ```
   Or open `http://<FLOATING_IP>:8000/docs` in your browser.
6. **Keep it running after you log out:** `nohup uvicorn app:app --host 0.0.0.0 --port 8000 > api.log 2>&1 &`

---

## 6. Limitations (worth mentioning in a report)
- There are no human labels, so we can't compute accuracy. Check the boxes by eye, or label a
  few images yourself to measure precision and recall.
- The small OWL-ViT model misses small or blurry flowers and sometimes boxes yellow leaves.
  OWLv2 (on Colab) is better.
- The official train/valid/test split puts copies of the same scene in different splits
  ("leakage"). It doesn't matter for zero-shot use, but it matters if you later *train* a model.
