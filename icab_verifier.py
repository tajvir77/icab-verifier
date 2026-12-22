# %% [markdown]
# # ICAB / ICMAB Certificate of Practice – Auto Verification (OCR → Lookup → Match)
# **Local version: VS Code + WSL (Ubuntu) + NVIDIA GPU (RTX 5070)** — single file, cell-by-cell (`# %%`) ba direct run.
#
# ## Kivabe chalabe
# - **Terminal:**  `python icab_verifier.py test`   → 1ta file diye test (age eta)
#                  `python icab_verifier.py full`   → folder-er sob PDF/image verify
#                  `python icab_verifier.py test /path/to/one_file.pdf`   → nirdishto 1ta file test
# - **VS Code cell-by-cell:** Cell 1 → Cell 12 order e Shift+Enter. (Interactive-e full chalate Cell 1-er `MODE = "full"` koro)
#
# ## Folder layout (WSL-er vitore — /mnt/c e na, slow)
# ```
# ~/icab_project/
#   icab_verifier.py            <- ei file
#   certificates/               <- 700+ certificate (PDF + jpg/png/tif...), subfolder thakleo hobe
#   cma_list/List_of_Practising_Firms_2026.pdf
#   output/                     <- auto toiri hobe (report, log, flagged copy)
#   .venv/
# ```
#
# ## One-time setup (WSL Ubuntu terminal) — Python 3.10 ~ 3.12
# ```
# sudo apt update && sudo apt install -y python3-venv python3-pip libgl1 libglib2.0-0
# cd ~/icab_project && python3 -m venv .venv && source .venv/bin/activate
# pip install --upgrade pip
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128      # RTX 50-series (Blackwell) er jonno cu128 lagbe
# pip install "transformers>=5.0.0" accelerate pymupdf rapidfuzz openpyxl pandas requests pillow numpy rapidocr-onnxruntime onnxruntime ipykernel
# python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"   # True + sm_120 thakte hobe
# ```
#
# ## Pipeline
# Render (PDF/image) → **auto-rotate** → text-line detect → **PaddleOCR-VL 1.6** (shob text pora: digital + handwritten, CA + CMA)
# → certificate type detect (CA/CMA) → field extract → CA: ICAB API / CMA: Practising-Firms PDF → compare → report
#
# - **CA:** Enrolment No, Name, Firm, Practice → ICAB API (purono + notun "Renewal" format)
# - **CMA:** Membership No, Name, In Practice, Firm(flexible) → "List of Practising Firms" PDF
# - **Name rule (CA + CMA, duidik-ei):** naam-er shurur `Md. / Mr. / Mrs. / Ms. / Dr. / Prof.` ignore.
#   `Md. Johir Khan` (certificate) == `Johir Khan` (API/list) → correct; ulta hole-o correct.
# - Result: `YES, CORRECT` / `NO, INCORRECT` / `NOT ENOUGH INFORMATION / INVALID INFORMATION` (+ `API ERROR` jodi network/API/list problem)
#
# ## Output (OUTPUT_FOLDER)
# `verification_report.xlsx` (Results + Summary + OCR_Text sheet), `verification_report.csv`, `verification_log.txt` (prottek file-er full details),
# `results_full.jsonl` (full row + OCR text; resume-er jonno), `Flagged_Incorrect/`, `Flagged_Not_Enough_Info/` (PDF/image-er COPY)

# %%
# Cell 1 – Imports + CONFIG
import os, re, io, sys, json, time, shutil, base64
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import requests
try:
    import pymupdf as fitz          # notun version
except ImportError:
    import fitz                     # purono version
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
from rapidfuzz import fuzz

# ========================= CONFIG (shudhu eita change korba) =========================
BASE            = Path.home() / "icab_project"                                  # WSL-er vitore: /home/<user>/icab_project
PDF_FOLDER      = BASE / "certificates"                                         # <-- 700+ certificate (PDF + image) ekhane rakho
CMA_LIST_PDF    = BASE / "cma_list" / "List_of_Practising_Firms_2026.pdf"       # <-- Cost & Management "List of Practising Firms" PDF
OUTPUT_FOLDER   = BASE / "output"                                               # <-- report, log, flagged copy ekhane jabe

MODE            = "test"   # "test" = shudhu 1ta file | "full" = folder-er sob file   (terminal e: python icab_verifier.py full)
TEST_FILE       = ""       # test mode-e kon file; faka rakhle certificates folder-er prothom file nibe

API_URL         = "https://api.icab.org.bd/api/v1/memberinfopagination"
ITEMS_PER_PAGE  = 10
RECURSIVE       = True     # subfolder-er file-o scan korbe
PDF_EXTS        = {".pdf"}
IMAGE_EXTS      = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
OCR_DPI         = 300      # PDF render DPI
MAX_PAGES       = 2        # certificate 1 page; 2 manei enough
IMG_MAX_SIDE    = 4000     # image-er boro side er upor hole choto kore (RAM/speed)
IMG_MIN_SIDE    = 2000     # image khub choto hole boro kore (line detect bhalo hoy)
FUZZY_THRESHOLD = 100      # Name/Firm match %. 100 = strict (recommended: 'Sajib'->'Sajid' o mismatch dhorbe)
                           # 90-95 dile OCR-er choto vul tolerate korbe, kintu 1 okkhor bodlano naam-o pass hoye jabe
COPY_FLAGGED    = True     # No / Not-enough file alada folder-e COPY hobe (original touch hobe na)
RESUME          = True     # True = age jegulo shesh hoyeche (output/results_full.jsonl) segulo skip kore baki theke chalbe
                           # code/rule bodle notun kore sob abar chalate chaile False koro (ba results_full.jsonl delete koro)

# ---- Image rotation ----
AUTO_ROTATE     = True     # image 90/180/270 ghuranu thakle auto sathik rotation-e anbe (+ choto tilt deskew)

# ---- Text pora: PaddleOCR-VL 1.6 (shob jaygay — digital + handwritten, CA + CMA) ----
PADDLE_VL_MODEL  = "PaddlePaddle/PaddleOCR-VL-1.6"
VL_FULLPAGE_FILL = True    # line-by-line read e kono field miss hole puro page-ta ekbar VL diye porbe (shudhu miss field fill korbe)
USE_TEXT_LAYER   = False   # False = PDF-er vitore real text thakleo VL diye pore (tumi chaiso). True = text layer age try korbe
REQUIRE_GPU      = True    # GPU na thakle (CPU onek slow) run bondho kore dibe

# Optional fallback: Claude Vision (Anthropic API) — shudhu CMA, VL result YES na hole. ANTHROPIC_API_KEY environment variable lagbe.
#   "off" = bondho (default) | "auto" = VL result YES na hole tabei
USE_VISION_FOR_CMA = "off"
ANTHROPIC_MODEL    = "claude-sonnet-5-5"

# ---- Firm compare ----
FIRM_IGNORE_SUFFIX = True  # CMA: certificate-e "& Associates"/"& Co."/"Ltd" miss hole (OCR/hat-er lekha) o firm core milley pass dhorbe
# =====================================================================================

STATUS_YES = "YES, CORRECT"
STATUS_NO  = "NO, INCORRECT"
STATUS_NEI = "NOT ENOUGH INFORMATION / INVALID INFORMATION"
STATUS_ERR = "API ERROR (retry later)"
FIELDS = ["enrolment_no", "name", "firm", "practice"]     # CA-er 4ta field

# %%
# Cell 2 – Input file list + page render (PDF + image) + per-file cache
def is_pdf(p):
    return Path(p).suffix.lower() == ".pdf"

def list_inputs(folder):
    """Folder (+subfolder) er sob PDF + image. Output folder ar CMA list PDF certificate hisabe count hobe na."""
    p = Path(folder)
    files = p.rglob("*") if RECURSIVE else p.glob("*")
    out_dir = Path(OUTPUT_FOLDER).resolve()
    skip = Path(CMA_LIST_PDF).resolve() if CMA_LIST_PDF else None
    res = []
    for f in files:
        if not f.is_file() or f.name.startswith((".", "~$")):
            continue
        if f.suffix.lower() not in (PDF_EXTS | IMAGE_EXTS):
            continue
        rf = f.resolve()
        if out_dir in rf.parents or (skip and rf == skip):
            continue
        res.append(f)
    return sorted(res)

def text_layer(pdf_path):
    # PDF-er vitore real text thakle (scanned na hole) seta  (shudhu USE_TEXT_LAYER=True hole)
    with fitz.open(str(pdf_path)) as doc:
        return "\n".join(p.get_text() for i, p in enumerate(doc) if i < MAX_PAGES)

def _render_pdf(pdf_path, dpi):
    zoom = dpi / 72
    imgs = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            if i >= MAX_PAGES:
                break
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
            imgs.append(Image.frombytes("L", (pix.width, pix.height), pix.samples))
    return imgs

def _flatten_to_gray(im):
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("L")

def _render_image(img_path):
    imgs = []
    with Image.open(str(img_path)) as im:
        for i in range(min(getattr(im, "n_frames", 1), MAX_PAGES)):
            im.seek(i)
            fr = _flatten_to_gray(ImageOps.exif_transpose(im))     # phone photo-er EXIF rotation thik kore
            w, h = fr.size
            m = max(w, h)
            if m > IMG_MAX_SIDE:
                fr.thumbnail((IMG_MAX_SIDE, IMG_MAX_SIDE), Image.LANCZOS)
            elif m < IMG_MIN_SIDE:
                k = IMG_MIN_SIDE / m
                fr = fr.resize((int(w * k), int(h * k)), Image.LANCZOS)
            imgs.append(fr)
    return imgs

def render_pages(path, dpi=OCR_DPI):
    return _render_pdf(path, dpi) if is_pdf(path) else _render_image(path)

# ---------- Per-file cache: ekbar render + VL korlei CA/CMA detect + extract duibar pora lagbe na ----------
_pdf_cache = {}

def get_images(path):
    c = _pdf_cache.setdefault(str(path), {})
    if "images" not in c:
        imgs = render_pages(path)
        if AUTO_ROTATE:                                   # ghuranu image sathik rotation-e (auto_orient: Cell 3)
            try:
                imgs = [auto_orient(im) for im in imgs]
            except Exception as e:
                print(f"auto-rotate skipped ({type(e).__name__}: {e})")
        c["images"] = imgs
    return c["images"]

def clear_pdf_cache(path=None):
    if path is None:
        _pdf_cache.clear()
    else:
        _pdf_cache.pop(str(path), None)

# %%
# Cell 3 – Auto-rotate + text-line detection
# NOTE: RapidOCR ekhane shudhu GEOMETRY-r kaje (rotation bujhte + line box ber korte). Certificate-er text PORA hoy PaddleOCR-VL diye (Cell 4).
ORIENT_WORDS = ["certificate", "practice", "institute", "chartered", "accountants", "bangladesh", "enrolment",
                "membership", "renewal", "renewed", "management", "granted", "period", "president", "secretary",
                "council", "executive", "hereby", "authority", "issued", "cost"]

_rapid = None
def get_rapid():
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR
        _rapid = RapidOCR()
    return _rapid

def _orient_probe(img):
    """Return (score, conf_sum, boxes). score = koyta certificate-er shabdo (Certificate/Practice/...) paoa gelo."""
    res, _ = get_rapid()(np.array(img.convert("RGB")))
    res = res or []
    letters = re.sub(r"[^a-z]", "", " ".join(r[1] for r in res).lower())
    score = sum(w in letters for w in ORIENT_WORDS)
    conf = sum(float(r[2]) * len(r[1]) for r in res)
    return score, conf, res

def _tilt_angle(res):
    """Line box-gulor slope theke median tilt (degree). + mane text dan-dike nichu hoye ache (clockwise)."""
    angs = []
    for box, txt, conf in res:
        (x0, y0), (x1, y1) = box[0], box[1]
        w, h = abs(x1 - x0), abs(box[3][1] - y0)
        if len(txt) >= 6 and w > 3 * max(h, 1):
            angs.append(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    return float(np.median(angs)) if len(angs) >= 3 else 0.0

def auto_orient(img):
    """Image 0/90/180/270 ghuranu thakle thik kore + choto tilt (1-15 degree) deskew."""
    small = img.copy()
    small.thumbnail((1600, 1600))
    fill_small = 255 if small.mode == "L" else (255, 255, 255)
    tried = {}
    for ang in (0, 90, 180, 270):
        rot = small if ang == 0 else small.rotate(ang, expand=True, fillcolor=fill_small)
        tried[ang] = _orient_probe(rot)
        if ang == 0 and tried[0][0] >= 5:            # already upright
            break
    best = max(tried, key=lambda a: (tried[a][0], tried[a][1]))
    fill = 255 if img.mode == "L" else (255, 255, 255)
    out = img if best == 0 else img.rotate(best, expand=True, fillcolor=fill)
    tilt = _tilt_angle(tried[best][2])               # choto tilt deskew
    if 1.0 <= abs(tilt) <= 15:
        out = out.rotate(tilt, expand=True, resample=Image.BICUBIC, fillcolor=fill)
    return out

_rapid_lines_eng = None
def detect_lines(img, pad_x=18, pad_y=0.35):
    """Printed + hat-er lekha duitoi-r text line box ber kore (low threshold). Return [(x0,y0,x1,y1), ...] top->bottom."""
    global _rapid_lines_eng
    if _rapid_lines_eng is None:
        from rapidocr_onnxruntime import RapidOCR
        _rapid_lines_eng = RapidOCR()
    res, _ = _rapid_lines_eng(np.array(img.convert("RGB")), text_score=0.0, box_thresh=0.3, unclip_ratio=1.8)
    boxes = []
    for box, txt, conf in (res or []):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if (y1 - y0) >= 14 and (x1 - x0) >= 14:
            boxes.append([x0, y0, x1, y1])
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    lines = []                       # har line: {"box": [x0,y0,x1,y1], "yc": [..], "h": [..]}
    for b in boxes:
        yc, h = (b[1] + b[3]) / 2, b[3] - b[1]
        for ln in lines:             # center-y kachakachi + horizontally overlap kore na -> same line (cascade merge ghote na)
            ref_h = min(h, float(np.median(ln["h"])))
            same_row = abs(yc - float(np.mean(ln["yc"]))) < 0.45 * ref_h
            no_x_overlap = b[0] >= ln["box"][2] - 10 or b[2] <= ln["box"][0] + 10
            if same_row and (no_x_overlap or len(ln["yc"]) == 1):
                bx = ln["box"]
                bx[0], bx[1], bx[2], bx[3] = min(bx[0], b[0]), min(bx[1], b[1]), max(bx[2], b[2]), max(bx[3], b[3])
                ln["yc"].append(yc); ln["h"].append(h)
                break
        else:
            lines.append({"box": list(b), "yc": [yc], "h": [h]})
    lines = [ln["box"] for ln in lines]
    W, H = img.size
    out = []
    for x0, y0, x1, y1 in sorted(lines, key=lambda l: l[1]):
        py = int((y1 - y0) * pad_y)
        out.append((max(0, int(x0) - pad_x), max(0, int(y0) - py), min(W, int(x1) + pad_x), min(H, int(y1) + py)))
    return out

# %%
# Cell 4 – PaddleOCR-VL 1.6 engine (SHOB text pora ekhan theke: digital + handwritten, CA + CMA)
_vl = {}

def check_gpu(require=True):
    import torch
    if not torch.cuda.is_available():
        msg = ("CUDA GPU paoa jayni (torch.cuda.is_available() = False). WSL e `nvidia-smi` cholche ki? "
               "torch cu128 build install hoyeche ki? (file-er shurur-r setup dekho)")
        if require:
            raise RuntimeError(msg)
        print("WARNING:", msg)
        return
    cap = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | capability {cap[0]}.{cap[1]} | VRAM free {free / 2**30:.1f}/{total / 2**30:.1f} GB | torch {torch.__version__}")
    if cap[0] >= 12 and not any(a in ("sm_120", "compute_120") for a in torch.cuda.get_arch_list()):
        raise RuntimeError("Ei torch build RTX 50-series (Blackwell, sm_120) support kore na. "
                           "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")

def get_vl():
    if "model" not in _vl:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            print("WARNING: GPU paoa jayni – PaddleOCR-VL CPU-te onek slow hobe")
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        print(f"Loading {PADDLE_VL_MODEL} ... (prothom bar ~2 GB download hobe)")
        _vl["model"] = AutoModelForImageTextToText.from_pretrained(PADDLE_VL_MODEL, dtype=dtype).to(device).eval()
        _vl["proc"] = AutoProcessor.from_pretrained(PADDLE_VL_MODEL)
        _vl["torch"] = torch
        print(f"PaddleOCR-VL loaded: {PADDLE_VL_MODEL} on {device} ({dtype})")
    return _vl["model"], _vl["proc"], _vl["torch"]

def vl_read(img, prompt="OCR:", max_new_tokens=128, max_pix_mult=1280):
    """1ta image/crop-er text PaddleOCR-VL diye pore."""
    model, proc, torch = get_vl()
    img = img.convert("RGB")
    w, h = img.size
    if h < 64:                                          # khub choto line crop hole safe-side-e pad
        canvas = Image.new("RGB", (w, 64), (255, 255, 255)); canvas.paste(img, (0, (64 - h) // 2)); img = canvas
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    inputs = proc.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": {"shortest_edge": proc.image_processor.size["shortest_edge"],
                                                     "longest_edge": max_pix_mult * 28 * 28}}},
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    ids = out[0, inputs["input_ids"].shape[-1]:].tolist()
    if ids[-1:] == [proc.tokenizer.eos_token_id]:
        ids.pop()
    return re.sub(r"\s+", " ", proc.decode(ids, skip_special_tokens=True)).strip()

def vl_page_lines(path):
    """Page-1 oriented image -> line crop -> VL OCR (line by line). Return list of line texts. (cached)"""
    c = _pdf_cache.setdefault(str(path), {})
    if "vl_lines" not in c:
        img = get_images(path)[0].convert("RGB")
        texts, kept = [], []
        for box in detect_lines(img):
            t = vl_read(img.crop(box))
            if re.search(r"[A-Za-z0-9]", t or ""):
                texts.append(t); kept.append(box)
        c["vl_lines"], c["vl_boxes"] = texts, kept
    return c["vl_lines"]

def vl_lines_text(path):
    return "\n".join(vl_page_lines(path))

def vl_fullpage_text(path):
    """Puro page ekbar-e VL diye pora (line-by-line e field miss hole fallback). (cached)"""
    c = _pdf_cache.setdefault(str(path), {})
    if "vl_full" not in c:
        img = get_images(path)[0].convert("RGB")
        bbox = ImageOps.invert(img.convert("L")).point(lambda p: 255 if p > 40 else 0).getbbox()   # white margin kete dei
        if bbox:
            img = img.crop(bbox)
        c["vl_full"] = vl_read(img, max_new_tokens=700, max_pix_mult=2048)
    return c["vl_full"]

def save_debug_image(path, out_png):
    """DEBUG: oriented image + VL-er line box draw kore save kore (cache-e VL result thaka lagbe)."""
    c = _pdf_cache.get(str(path), {})
    if "vl_boxes" not in c:
        return None
    img = get_images(path)[0].convert("RGB")
    d = ImageDraw.Draw(img)
    for i, b in enumerate(c["vl_boxes"]):
        d.rectangle(tuple(b), outline=(255, 0, 0), width=4)
        d.text((b[0], max(0, b[1] - 16)), str(i), fill=(255, 0, 0))
    img.thumbnail((1400, 1900))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png

# %%
# Cell 5 – CA certificate theke 4ta field extract (purono + notun 'Renewal' type, duitoi) — text ashe PaddleOCR-VL theke
def _clean(s):
    return re.sub(r"\s+", " ", s or "").strip()

ENROL_RE = r"En\w{3,8}\s*No\.?"      # "Enrolment No." (OCR-er choto vul tolerate kore)

def extract_renewal_firm(flat):
    """Notun (renewal) CA certificate-er firm name: Enrolment No.-er por theke "on the <date>"/"is hereby renewed"-er age porjonto."""
    m = re.search(ENROL_RE + r"\s*[:\-]?\s*\d{1,7}\b(.*)$", flat, re.I)
    if not m:
        return None
    rest = m.group(1)
    # "on the 17th day of November 2016" / "is hereby renewed" theke kete dei
    rest = re.split(r"\b(?:on\s+the|is\s+hereby|hereby\s+renewed|by\s+authority)\b|\b\d{1,2}\s*(?:st|nd|rd|th)\b|\bday\s+of\b", rest, maxsplit=1, flags=re.I)[0]
    rest = re.sub(r"[.\u2026_]{2,}", " ", rest)                       # dotted leader line ".........."
    rest = _clean(rest)
    rest = re.sub(r"^(?:of|0f)\b[\s:,;|_-]*", "", rest, flags=re.I)  # "of SKZ ISLAM & CO."  (of age)
    rest = re.sub(r"[\s:,;|_-]*\b(?:of|0f)\b[\s.,;:|_-]*$", "", rest, flags=re.I)  # preserves "Co." dot
    rest = rest.strip(" ,;:|_-")
    if len(rest) >= 2 and re.search(r"[A-Za-z]{2}", rest):
        return rest
    return None

def extract_fields(text):
    out = dict.fromkeys(FIELDS)
    lines = [_clean(l) for l in text.splitlines() if _clean(l)]
    flat = _clean(text)

    # 1) Enrolment No  (top-er "No. 1098" certificate serial; seta ignore hobe)
    m = re.search(ENROL_RE + r"\s*[:\-]?\s*(\d{1,7})", flat, re.I)
    if m:
        out["enrolment_no"] = m.group(1)

    # 2) Name  -> "This is to Certify that <NAME> Enrolment No."
    name_raw = None
    m = re.search(r"cert\w*\s*that\s+(.{3,80}?)\s+" + ENROL_RE, flat, re.I)
    if m:
        name_raw = m.group(1)
    else:   # blackletter font OCR na porle: "Enrolment" line-er ager line
        for i, l in enumerate(lines):
            if re.search(ENROL_RE, l, re.I) and i > 0:
                name_raw = lines[i - 1]
                break
    if name_raw:
        name_raw = re.sub(r"[^A-Za-z.'\-\s]", " ", name_raw)
        name_raw = re.sub(r"\b(ACA|FCA)\b", " ", name_raw, flags=re.I)    # ACA/FCA count hobe na
        name_raw = re.sub(r"(?<=[a-z.])(ACA|FCA)\s*$", "", name_raw.strip())   # OCR space drop korle: "SajibHowladerACA"
        out["name"] = _clean(name_raw).strip(" -'.") or None      # OCR-er stray "-" / "." muche dewa

    # 3) Firm
    #   (a) PURONO type : "Enrolment No. 2058 of <FIRM> is entitled to practice"
    m = re.search(ENROL_RE + r"\s*[:\-]?\s*\d{1,7}\s*[o0]f\s*(.{2,120}?)\s+(?:is\s+)?enti\w*\s+to\b", flat, re.I)
    if m:
        out["firm"] = m.group(1).strip(" ,;:|_-") or None
    #   (b) NOTUN type (Form-ICAB-06 "Renewal of Certificate of Practice"):
    #       "Enrolment No. 1394 / SKZ ISLAM & CO. / of / on the 17th day of November 2016 / is hereby renewed ..."
    #       OCR-e firm "of"-er ageo ashte pare, pore-o ashte pare -> duita order-i handle kora hoyeche
    if not out["firm"]:
        out["firm"] = extract_renewal_firm(flat)

    # 4) Practice -> "entitled to practice" / "Certificate of Practice"
    if re.search(r"entitled\s+to\s+practi[cs]e|certificate\s+of\s+practi[cs]e", flat, re.I):
        out["practice"] = "In Practice"

    return out

def extract_from_pdf(path):
    """CA certificate: PaddleOCR-VL (line-by-line) -> kono field miss hole puro page VL. Return (fields, all_text, method)."""
    merged = dict.fromkeys(FIELDS)
    all_text, used = "", []

    def absorb(text, tag):
        f = extract_fields(text)
        for k in FIELDS:
            if not merged[k] and f[k]:
                merged[k] = f[k]
        used.append(tag)

    def done():
        return all(merged.values())

    # 0) (optional) PDF text layer — default bondho, karon tumi shob jaygay VL chaiso
    if USE_TEXT_LAYER and is_pdf(path):
        try:
            layer = text_layer(path)
        except Exception:
            layer = ""
        if len(layer.strip()) > 50:
            all_text += layer
            absorb(layer, "text-layer")

    # 1) PaddleOCR-VL line-by-line
    if not done():
        txt = vl_lines_text(path)
        all_text += "\n" + txt
        absorb(txt, "paddleocr-vl-lines")

    # 2) kono field miss hole puro page VL diye (shudhu miss field fill)
    if not done() and VL_FULLPAGE_FILL:
        full = vl_fullpage_text(path)
        all_text += "\n[fullpage] " + full
        absorb(full, "paddleocr-vl-fullpage")
    return merged, all_text, " > ".join(used)

# %%
# Cell 6 – ICAB API theke member info (CA)
_api_cache = {}

def norm_enrol(x):
    d = re.sub(r"\D", "", str(x or ""))
    return d.lstrip("0") or ("0" if d else "")

def fetch_member(enrol):
    """Return (member_dict_or_None, error_or_None).
    stext general search, tai ek-er beshi result ashte pare -> userkeyid exact match kora record-i nibo."""
    key = norm_enrol(enrol)
    if key in _api_cache:
        return _api_cache[key]
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    member, error = None, None
    try:
        for page in range(1, 6):
            params = {"stext": key, "pageno": page, "itemno": ITEMS_PER_PAGE}
            data = None
            for attempt in range(3):                       # 3 bar retry
                try:
                    r = requests.get(API_URL, params=params, headers=headers, timeout=30)
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
            items = data.get("memberinfo") or []
            for m in items:
                if norm_enrol(m.get("userkeyid")) == key:
                    member = m
                    break
            if member or len(items) < ITEMS_PER_PAGE:
                break
    except Exception as e:
        error = str(e)
    result = (member, error)
    if error is None:                                      # error cache korbo na
        _api_cache[key] = result
    time.sleep(0.3)                                        # API-ke chap na dewar jonno
    return result

# %%
# Cell 7 – Cost & Management (CMA): "List of Practising Firms" PDF parse
# (Eta reference table — PDF-er text layer + font/position theke pora hoy, OCR na. Certificate-er text VL diye pora hoy.)
CMA_BADGE = re.compile(r"^([FA])\s*-\s*(\d{3,4})$")
CMA_STOP  = re.compile(r"\b(FCMA|ACMA|FCA|ACA|FCS|ACS|MBA|M\.?\s?COM|B\.?\s?COM|BBA|CEO|Principal|Princapal|Partner|"
                       r"CSRA|MBS|DAIBB|LL\.?B|PhD|CMA|CPA|FIMC|MIPA|AFA|CIPA|PGDCS|MCS|MCA|DMS|MNIA|ACEA|MI Mgt)\b|^[()]", re.I)

def parse_cma_pdf(pdf_path):
    entries = []
    with fitz.open(str(pdf_path)) as doc:
        for pno, page in enumerate(doc, 1):
            spans = []
            for b in page.get_text("dict")["blocks"]:
                for l in b.get("lines", []):
                    for s in l["spans"]:
                        t = re.sub(r"\s+", " ", s["text"]).strip()
                        if t:
                            spans.append({"x0": s["bbox"][0], "x1": s["bbox"][2], "y0": s["bbox"][1],
                                          "y1": s["bbox"][3], "font": s["font"], "size": s["size"], "t": t})
            badges = [s for s in spans if CMA_BADGE.match(s["t"]) and s["x1"] > 280]          # F-0463 / A-1718 (right column)
            firms = sorted([s for s in spans
                            if ("Bold" in s["font"] or "Zurich" in s["font"]) and 55 < s["x0"] < 85 and s["size"] >= 6.9
                            and s["y0"] > 40 and not CMA_BADGE.match(s["t"]) and s["t"] != "Name of Firm"],
                           key=lambda s: s["y0"])                                              # firm name (left, bold)
            if not firms or not badges:
                continue
            right = [s for s in spans if s["x1"] >= 300 and s["x0"] >= 200]                    # Proprietor/Partners column
            for bd in sorted(badges, key=lambda s: s["y0"]):
                owner = firms[0]
                for f in firms:                                  # badge ta kon firm-er card-e (y position)
                    if f["y0"] - 15 <= bd["y0"]:
                        owner = f
                nxt = [b2["y0"] for b2 in badges if b2["y0"] > bd["y0"] + 2]
                limit = min(nxt) if nxt else 1e9
                cand = sorted([s for s in right if bd["y1"] - 3 <= s["y0"] < limit - 1 and not CMA_BADGE.match(s["t"])],
                              key=lambda s: s["y0"])
                parts = []                                       # badge-er THIK NICHER naam (credential/FCMA line-er age porjonto)
                for s in cand:
                    t = s["t"]
                    mm = re.search(r"\s+(FCMA|ACMA)\b.*$", t)
                    if mm and mm.start() > 0:                    # "Mr. Md. Abdul Hannan FCMA" – ek line-e naam + designation
                        parts.append(t[:mm.start()].strip())
                        break
                    if CMA_STOP.search(t):
                        break
                    parts.append(t)
                    if len(parts) >= 3:
                        break
                m = CMA_BADGE.match(bd["t"])
                entries.append({"letter": m.group(1), "num": int(m.group(2)), "member_no": f"{m.group(1)}-{m.group(2).zfill(4)}",
                                "name": " ".join(parts), "firm": owner["t"], "page": pno})
    return entries

_cma_by_key, _cma_by_num, _cma_loaded = {}, {}, None

def load_cma_list(force=False):
    """CMA list PDF ekbar-i parse hoy (cache). Return: entries count"""
    global _cma_by_key, _cma_by_num, _cma_loaded
    if _cma_loaded is not None and not force:
        return _cma_loaded
    if not CMA_LIST_PDF or not Path(CMA_LIST_PDF).exists():
        raise FileNotFoundError(f"CMA_LIST_PDF paoa jayni: {CMA_LIST_PDF}")
    entries = parse_cma_pdf(CMA_LIST_PDF)
    if len(entries) < 50:
        raise RuntimeError(f"CMA list theke matro {len(entries)} ta entry parse hoyeche – PDF layout bodle gele parser check korte hobe")
    _cma_by_key, _cma_by_num = {}, {}
    for e in entries:
        _cma_by_key.setdefault((e["letter"], e["num"]), []).append(e)
        _cma_by_num.setdefault(e["num"], []).append(e)
    _cma_loaded = len(entries)
    print(f"CMA practising list loaded: {len(entries)} partner/proprietor entries, {len({e['firm'] for e in entries})} firms")
    return _cma_loaded

def cma_candidates(letter, num):
    # letter jana thakle (F/A) shudhu oi series; na jana thakle shudhu number diye (duita-i asle naam diye alada kora hobe)
    load_cma_list()
    n = int(num)
    return list(_cma_by_key.get((letter, n), [])) if letter else list(_cma_by_num.get(n, []))

# %%
# Cell 8 – CMA certificate theke field extract (text ashe PaddleOCR-VL theke) + optional Claude Vision fallback
def clean_cma_name(raw):
    if not raw:
        return None
    s = re.sub(r"\bmr\.?\s*/\s*ms\.?", " ", raw, flags=re.I)           # "Mr./Ms."
    s = re.sub(r"\b(FCMA|ACMA)\b", " ", s, flags=re.I)
    s = re.sub(r"[^A-Za-z.'\-\s]", " ", s)
    s = re.sub(r"\.{2,}", " ", s)
    return _clean(s).strip(" -'.") or None

def split_member_no(s):
    m = re.search(r"([FfAa])?\W*?(\d{1,4})(?!\d)", s or "")
    return ((m.group(1) or "").upper() or None, m.group(2).zfill(4)) if m else (None, None)

def extract_cma_fields(text):
    out = {"membership_no": None, "letter": None, "num": None, "name": None, "firm": None, "practice": None}
    flat = _clean(text)
    flat = re.sub(r"\b([FfAa])\s?\.?\s?[Cc]\s?\.?\s?[Mm]\s?\.?\s?[Aa]\b\.?", lambda m: m.group(1).upper() + "CMA", flat)   # F.C.M.A -> FCMA

    # designation (letter jodi OCR na pore): FCMA/Fellow -> F, ACMA/Associate member -> A
    desig = None
    if re.search(r"\bFCMA\b|\bfellow\b", flat, re.I):
        desig = "F"
    elif re.search(r"\bACMA\b|\bassociate\s+member\b", flat, re.I):
        desig = "A"

    # 1) Membership No  ("Membership No. F-0893"; OCR-er dot/space tolerate; number obosshoi 4 digit, jemon 0893)
    raw_letter, num = None, None
    m = re.search(r"mem\w{3,10}\s*no\.?", flat, re.I)
    if m:
        seg = re.sub(r"[\s._,:;]", "", flat[m.end(): m.end() + 30])
        m2 = re.match(r"([A-Za-z0-9]?)[-\u2013\u2014]?(\d{4})(?!\d)", seg)
        if m2:
            raw_letter, num = m2.group(1), m2.group(2)
    if not num:                                              # OCR line order bhenge gele: jekhanei "F-0893" ache
        m3 = re.search(r"\b([FfAa])\s*[-\u2013\u2014]\s*(\d{4})(?!\d)", flat)
        if m3:
            raw_letter, num = m3.group(1), m3.group(2)
    if num:
        letter = raw_letter.upper() if raw_letter and raw_letter.upper() in ("F", "A") else desig
        out.update(letter=letter, num=num, membership_no=f"{letter}-{num}" if letter else num)

    # 2) Name  -> "certify that <NAME> FCMA Membership No."   ba   "Mr./Ms. <NAME> FCMA of <FIRM>"
    name_raw = None
    mm = re.search(r"certi\w*\s*that\W*(.{3,90}?)\s*(?:\bFCMA\b|\bACMA\b|mem\w{3,10}\s*no)", flat, re.I)
    if mm:
        name_raw = mm.group(1)
    else:
        mm = re.search(r"mr\.?\s*/\s*ms\.?\s*(.{3,90}?)\s*\b(?:FCMA|ACMA)\b", flat, re.I)
        if mm:
            name_raw = mm.group(1)
    out["name"] = clean_cma_name(name_raw)

    # 3) Firm: "Mr./Ms. <PERSON NAME> FCMA of <FIRM NAME>"  (person naam = of-er age, firm naam = of-er pore)
    mm = re.search(r"\b(?:FCMA|ACMA)\b[\s.,:;]*(?:of|0f)\b\s*(.{2,140}?)(?:\s*\bmem\w{3,10}\s*no|\s*\bfor\s+the\s+period|$)", flat, re.I)
    if mm:
        firm = re.sub(r"[.\u2026_]{2,}", " ", mm.group(1))
        firm = re.sub(r"\b[EeεЕ]\.?\s+(?=Associates?\b)", "& ", firm)          # hat-er "&" prai "E."/"ε" pora hoy
        firm = _clean(firm).strip(" ,;:|_-.")
        # wrapped line: "... Consultants" (line 1) + "& Associates" (niche, dan-dike) -> OCR-e "for the period from & Associates" hoye ashte pare
        cont = re.search(r"period\s*from\s*((?:&|and)\s+[A-Za-z]{3,})\b", flat, re.I)
        if cont and cont.group(1).lower() not in firm.lower():
            firm = _clean(firm + " " + cont.group(1))
        out["firm"] = firm or None

    # 4) Practice (certificate-ta "Certificate of Practice")
    if re.search(r"certificate\s*of\s*practi[cs]e|entitled\s+to\s+practi[cs]e", flat, re.I):
        out["practice"] = "In Practice"
    return out

def cma_extract(path):
    """CMA fields: PaddleOCR-VL line-by-line; kono field miss hole (VL_FULLPAGE_FILL) puro page VL diye shudhu miss field fill kore."""
    f = extract_cma_fields(vl_lines_text(path))
    if VL_FULLPAGE_FILL and not (f["num"] and f["name"] and f["firm"]):
        try:
            f2 = extract_cma_fields(vl_fullpage_text(path))
            for k in ("letter", "num", "membership_no", "name", "firm"):
                if not f[k] and f2[k]:
                    f[k] = f2[k]
        except Exception:
            pass
    return f

# ---------- Optional: Claude Vision (USE_VISION_FOR_CMA = "auto") ----------
VISION_PROMPT = """This is a scanned or photographed Certificate of Practice issued by The Institute of Cost and Management Accountants of Bangladesh (ICMAB). Several fields are handwritten.
Return ONLY a JSON object (no markdown, no explanation) with these keys:
"membership_no": the membership number exactly as written, e.g. "F-0893" or "A-1718" (null if not clearly readable)
"name": the member's full name exactly as written, WITHOUT "Mr./Ms." and WITHOUT FCMA/ACMA (null if not clearly readable)
"designation": "FCMA" or "ACMA" if written, otherwise null
"firm": the firm name if the certificate mentions one (for example after the word "of" following the name), otherwise null
Transcribe exactly what is written. Do not guess, correct or complete anything; use null for anything you cannot clearly read."""

def cma_vision_extract(path):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    img = get_images(path)[0].convert("RGB").copy()
    img.thumbnail((1800, 1800))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    payload = {"model": ANTHROPIC_MODEL, "max_tokens": 400,
               "messages": [{"role": "user", "content": [
                   {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                "data": base64.b64encode(buf.getvalue()).decode()}},
                   {"type": "text", "text": VISION_PROMPT}]}]}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    r = None
    for attempt in range(3):
        r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=90)
        if r.status_code in (429, 500, 502, 503, 529) and attempt < 2:
            time.sleep(3 * (attempt + 1))
            continue
        break
    r.raise_for_status()
    txt = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    js = re.search(r"\{.*\}", txt, re.S)
    if not js:
        raise ValueError("Vision response e JSON paoa jayni")
    d = json.loads(js.group(0))

    letter, num = split_member_no(d.get("membership_no"))
    desig = (d.get("designation") or "").upper()
    if not letter:
        letter = "F" if "FCMA" in desig else ("A" if "ACMA" in desig else None)
    out = {"membership_no": None, "letter": letter, "num": num, "name": clean_cma_name(d.get("name")),
           "firm": (d.get("firm") or "").strip(" ,;:|_-.") or None, "practice": "In Practice"}
    if num:
        out["membership_no"] = f"{letter}-{num}" if letter else num
    return out

# %%
# Cell 9 – Compare helpers + NAME RULE (Md./Mr./Mrs. ignore — CA + CMA duitoi-te, duidik-ei)
def norm_text(s):
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def firm_main(s):
    # "Chartered Accountants" theke shuru kore porer sob bad -> shudhu firm-er prothom part
    return re.split(r"\bchartered accountants?\b", norm_text(s))[0].strip()

def firm_forms(s):
    # Firm naam-er possible "prothom part" gulo: full / "Chartered Accountants"-er age porjonto / prothom comma-r age porjonto
    forms = {norm_text(s), firm_main(s), norm_text((s or "").split(",")[0])}
    return {f for f in forms if f}

def compact(s):
    return re.sub(r"\s+", "", s or "")

def score(a, b):
    # space ignore kore compare: "MA Fazal & Co." == "M A Fazal & Co."
    a, b = compact(a), compact(b)
    return float(fuzz.ratio(a, b)) if a and b else 0.0

def firm_score(cert_firm, api_firm):
    # API-te "Akhtar Amir & Co., Chartered Accountants" ba "Akhtar Amir & Co." -- dui-i certificate-er "Akhtar Amir & Co." er sathe match
    a, b = firm_main(cert_firm), firm_main(api_firm)
    return max([score(a, f) for f in firm_forms(api_firm)] + [score(f, b) for f in firm_forms(cert_firm)])

# ---- Name rule ----
TITLE_TOKENS = {"md", "mr", "mrs", "ms", "miss", "dr", "prof"}      # naam-er SHURUR ei gulo ignore
CREDENTIALS_RE = re.compile(r"\b(aca|fca|acma|fcma)\b")             # ACA/FCA/ACMA/FCMA count hobe na

def _name_tokens(s):
    s = CREDENTIALS_RE.sub(" ", (s or "").lower())
    return re.sub(r"[^a-z\s]", " ", s).split()

def norm_person_name(s):
    """lowercase, punctuation/credential bad, shurur Md./Mr./Mrs./Ms./Dr./Prof. bad. 'Md. Johir Khan' -> 'johir khan'"""
    toks = _name_tokens(s)
    while len(toks) > 1 and toks[0] in TITLE_TOKENS:
        toks.pop(0)
    return " ".join(toks)

def title_note(a, b):
    # naam match hoyeche kintu shudhu title-er karone alada chilo -> report-e likhe dei (audit-er jonno)
    same_core = compact(norm_person_name(a)) == compact(norm_person_name(b))
    differs_raw = compact(" ".join(_name_tokens(a))) != compact(" ".join(_name_tokens(b)))
    return " (Md./Mr./Mrs. title ignored in name)" if (same_core and differs_raw) else ""

def near_note(s):
    # strict mode-e boro mismatch na, kintu khub kachakachi hole: OCR vul hote pare
    return " [near match - possible OCR error, check manually]" if 85 <= s < FUZZY_THRESHOLD else ""

def new_row(path):
    return {"file": Path(path).name, "status": None, "details": "",
            "cert_enrolment": None, "cert_name": None, "cert_firm": None, "cert_practice": None,
            "api_enrolment": None, "api_name": None, "api_firm": None, "api_practice": None,
            "name_score": None, "firm_score": None, "extract_method": "", "file_path": str(path),
            "cert_type": None, "reference": None, "seconds": None, "ocr_text": ""}

def verify_ca_pdf(path):      # Chartered Accountants certificate (ICAB API)
    row = new_row(path)
    try:
        cert, _, method = extract_from_pdf(path)
    except Exception as e:
        row.update(status=STATUS_NEI, details=f"File read/OCR failed: {type(e).__name__}: {e}")
        return row
    row.update(cert_enrolment=cert["enrolment_no"], cert_name=cert["name"], cert_firm=cert["firm"],
               cert_practice=cert["practice"], extract_method=method)

    if not cert["enrolment_no"]:
        row.update(status=STATUS_NEI, details="Enrolment No. could not be extracted from the certificate")
        return row

    member, err = fetch_member(cert["enrolment_no"])
    if err:
        row.update(status=STATUS_ERR, details=f"API error: {err}")
        return row
    if member is None:
        row.update(status=STATUS_NEI,
                   details=f"Enrolment No. {cert['enrolment_no']} not found in ICAB API (invalid number or OCR misread)")
        return row

    api_name = member.get("nameinfoonly") or re.sub(r"\b(ACA|FCA)\b", "", member.get("username") or "", flags=re.I).strip()
    row.update(api_enrolment=member.get("userkeyid"), api_name=api_name,
               api_firm=member.get("userorgname"), api_practice=member.get("occupationalcategory"))

    mismatch, missing, name_note = [], [], ""

    # Enrolment: API lookup userkeyid exact match diyei hoyeche -> matched

    # Name (Md./Mr./Mrs. + ACA/FCA bad diye)
    if cert["name"]:
        s = score(norm_person_name(cert["name"]), norm_person_name(api_name))
        row["name_score"] = round(s, 1)
        if s < FUZZY_THRESHOLD:
            mismatch.append(f"NAME: certificate='{cert['name']}' | API='{api_name}' (similarity {s:.0f}%){near_note(s)}")
        else:
            name_note = title_note(cert["name"], api_name)
    else:
        missing.append("name")

    # Firm name (API-te ", Chartered Accountants" thakuk ba na thakuk, shudhu prothom part compare)
    if cert["firm"]:
        s = firm_score(cert["firm"], member.get("userorgname"))
        row["firm_score"] = round(s, 1)
        if s < FUZZY_THRESHOLD:
            mismatch.append(f"FIRM: certificate='{cert['firm']}' | API='{member.get('userorgname')}' (similarity {s:.0f}%){near_note(s)}")
    else:
        missing.append("firm name")

    # Practice
    if cert["practice"]:
        if norm_text(cert["practice"]) != norm_text(member.get("occupationalcategory")):
            mismatch.append(f"PRACTICE: certificate='{cert['practice']}' | API='{member.get('occupationalcategory')}'")
    else:
        missing.append("practice")

    if mismatch:
        extra = f" || (also not extracted: {', '.join(missing)})" if missing else ""
        row.update(status=STATUS_NO, details=" || ".join(mismatch) + extra)
    elif missing:
        row.update(status=STATUS_NEI, details="Not extracted from certificate: " + ", ".join(missing))
    else:
        row.update(status=STATUS_YES, details="All 4 parameters matched (Enrolment No, Name, Firm, Practice)" + name_note)
    return row

# %%
# Cell 10 – CMA verify + certificate type detect (CA / CMA) + main verify_pdf()
CMA_PRACTICE_TXT = "In Practice (listed in Practising Firms list)"

GENERIC_TAIL = re.compile(r"(?:\s+(?:and\s+)?(?:associates?|co|company|ltd|limited|pvt|private))+$")
def firm_core(s):
    """Firm naam-er shesher generic ongsho (& Associates / & Co. / Ltd ...) bad diye core."""
    t = norm_text(s)
    return GENERIC_TAIL.sub("", t).strip()

def cma_compare(path, cert, method):
    """CMA certificate-er 3 compulsory parameter (Membership No, Name, In Practice) + flexible Firm check."""
    row = new_row(path)
    row.update(cert_type="CMA", reference="CMA Practising Firms List", extract_method=method,
               cert_enrolment=cert["membership_no"], cert_name=cert["name"], cert_firm=cert["firm"],
               cert_practice=cert["practice"])

    if not cert["num"]:
        row.update(status=STATUS_NEI, details="Membership No. could not be extracted from the certificate")
        return row

    try:
        cands = cma_candidates(cert["letter"], cert["num"])
    except Exception as e:
        row.update(status=STATUS_ERR, details=f"CMA practising list error: {e}")
        return row
    shown = cert["membership_no"]
    if not cands:
        row.update(status=STATUS_NEI,
                   details=f"Membership No. {shown} not found in the Practising Firms list "
                           f"(invalid number, OCR misread, or not currently practising)")
        return row

    mismatch, missing, name_note = [], [], ""

    # Membership No -> list-e paoa gese (matched). Name: Proprietor/Partners-er oi membership-er niche-r naam (Md./Mr./Mrs. ignore)
    if cert["name"]:
        scored = [(score(norm_person_name(cert["name"]), norm_person_name(c["name"])), c) for c in cands]
        s, best = max(scored, key=lambda x: x[0])
    else:
        s, best = None, cands[0]
        missing.append("name")
    row.update(api_enrolment="; ".join(sorted({c["member_no"] for c in cands})), api_name=best["name"],
               api_firm="; ".join(dict.fromkeys(c["firm"] for c in cands if c["member_no"] == best["member_no"])),
               api_practice=CMA_PRACTICE_TXT)
    if s is not None:
        row["name_score"] = round(s, 1)
        if s < FUZZY_THRESHOLD:
            mismatch.append(f"NAME: certificate='{cert['name']}' | LIST='{best['name']}' (similarity {s:.0f}%){near_note(s)}")
        else:
            name_note = title_note(cert["name"], best["name"])

    # In Practice: membership + naam list-e mile gele by default "In Practice" (name mismatch hole upore-i NO hoye jabe)

    # Firm (flexible): certificate-e thakle shudhu tokhon list-er "Name of Firm"-er sathe milabe, na thakle ignore
    firm_note = ""
    if cert["firm"]:
        same_member = [c for c in cands if c["member_no"] == best["member_no"]]
        fs = max(score(norm_text(cert["firm"]), norm_text(c["firm"])) for c in same_member)
        suffix_only = False
        if FIRM_IGNORE_SUFFIX and fs < FUZZY_THRESHOLD:        # "& Associates" / "& Co." / "Ltd" miss hole core diye milabe
            fs_core = max(score(firm_core(cert["firm"]), firm_core(c["firm"])) for c in same_member)
            if fs_core >= FUZZY_THRESHOLD and len(firm_core(cert["firm"])) >= 4:
                fs, suffix_only = fs_core, True
        row["firm_score"] = round(fs, 1)
        if fs < FUZZY_THRESHOLD:
            mismatch.append(f"FIRM: certificate='{cert['firm']}' | LIST='{best['firm']}' (similarity {fs:.0f}%){near_note(fs)}")
        else:
            firm_note = " + Firm" + (" (only generic suffix like '& Associates/Co.' differs)" if suffix_only else "")
    else:
        firm_note = " (Firm name not on certificate - ignored)"

    if mismatch:
        extra = f" || (also not extracted: {', '.join(missing)})" if missing else ""
        row.update(status=STATUS_NO, details=" || ".join(mismatch) + extra)
    elif missing:
        row.update(status=STATUS_NEI, details="Not extracted from certificate: " + ", ".join(missing))
    else:
        row.update(status=STATUS_YES, details=f"Matched: Membership No, Name, In Practice{firm_note}{name_note}")
    return row

def verify_cma_pdf(path):
    """CMA: PaddleOCR-VL (line-by-line + fullpage fill). USE_VISION_FOR_CMA='auto' hole VL result YES na hole Claude Vision."""
    row = cma_compare(path, cma_extract(path), "paddleocr-vl")
    if row["status"] == STATUS_YES or (USE_VISION_FOR_CMA or "off").lower() != "auto":
        return row
    try:
        v_row = cma_compare(path, cma_vision_extract(path), "paddleocr-vl > claude-vision")
        v_row["details"] += f"   (PaddleOCR-VL result was: {row['status']})"
        return v_row
    except Exception as e:
        row["extract_method"] += f" > vision-skipped({'no ANTHROPIC_API_KEY' if 'not set' in str(e) else type(e).__name__})"
        return row

# ---------- Certificate type detect: CMA ba CA ----------
CMA_SIGNS = ["membershipno", "costandmanagement", "managementaccountant", "costmanagement", "icmab"]
CA_SIGNS  = ["enrolment", "enrollment", "charteredaccountant", "icab"]

def detect_signs(text):
    t = re.sub(r"[^a-z]", "", (text or "").lower())
    cma = sum(s in t for s in CMA_SIGNS) + (1 if re.search(r"\b(FCMA|ACMA)\b", text or "") else 0)
    ca = sum(s in t for s in CA_SIGNS) + (1 if re.search(r"\b(FCA|ACA)\b", text or "") else 0)
    return cma, ca

def detect_cert_type(path):
    """Return (type, text). type = 'CMA' / 'CA'. Text ashe PaddleOCR-VL theke (cache hoy, extract-e abar pora lagbe na).
    Kono sign na pele puro page VL diye ekbar try, tarpor CA (age-r moto)."""
    txt = ""
    if USE_TEXT_LAYER and is_pdf(path):
        try:
            txt += text_layer(path) + "\n"
        except Exception:
            pass
    txt += vl_lines_text(path)
    cma, ca = detect_signs(txt)
    if cma == 0 and ca == 0 and VL_FULLPAGE_FILL:
        txt += "\n" + vl_fullpage_text(path)
        cma, ca = detect_signs(txt)
    return ("CMA" if cma > ca else "CA"), txt

# ---------- Main entry: shob jaygay ei verify_pdf() (PDF + image duitoi) ----------
def verify_pdf(path):
    t0 = time.time()
    try:
        ctype, _ = detect_cert_type(path)
        if ctype == "CMA":
            row = verify_cma_pdf(path)
        else:
            row = verify_ca_pdf(path)
            row.update(cert_type="CA", reference="ICAB API")
        c = _pdf_cache.get(str(path), {})                       # full OCR text report-e rakhar jonno (cache clear hobar age)
        parts = ["\n".join(c.get("vl_lines", []))]
        if c.get("vl_full"):
            parts.append("[fullpage]\n" + c["vl_full"])
        row["ocr_text"] = "\n".join(p for p in parts if p).strip()
        row["seconds"] = round(time.time() - t0, 1)
        return row
    finally:
        clear_pdf_cache(path)       # memory bachate

# %%
# Cell 11 – Report: Excel (colored) + CSV + full-details log + JSONL (resume)
ICON = {STATUS_YES: "✅", STATUS_NO: "❌", STATUS_NEI: "⚠️", STATUS_ERR: "🔌"}
REPORT_COLS = ["file", "cert_type", "status", "details", "reference", "cert_enrolment", "cert_name", "cert_firm",
               "cert_practice", "api_enrolment", "api_name", "api_firm", "api_practice", "name_score", "firm_score",
               "extract_method", "seconds", "file_path"]
_ILLEGAL_XL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

def _xl(v):
    return _ILLEGAL_XL.sub("", v) if isinstance(v, str) else v

def row_text(row, idx=None, total=None):
    head = f"[{idx}/{total}] " if idx else ""
    return "\n".join([
        f"{head}{row['file']}   <{row.get('cert_type')}>   ({row.get('seconds')}s)",
        f"   Certificate : enrol={row['cert_enrolment']} | name={row['cert_name']} | firm={row['cert_firm']} | practice={row['cert_practice']}",
        f"   Reference   : enrol={row['api_enrolment']} | name={row['api_name']} | firm={row['api_firm']} | practice={row['api_practice']}",
        f"   Scores      : name={row['name_score']} | firm={row['firm_score']} | method={row['extract_method']}",
        f"   {ICON.get(row['status'], '')} {row['status']}  —  {row['details']}",
        ""])

def _paths():
    out = Path(OUTPUT_FOLDER)
    return out, out / "results_full.jsonl", out / "verification_log.txt"

def append_row(row, text):
    """Prottek file shesh hoyei disk-e: JSONL (full row + OCR text) + human-readable log."""
    out, jl, lg = _paths()
    with open(jl, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    with open(lg, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def reset_outputs():
    out, jl, lg = _paths()
    for p in (jl, lg):
        if p.exists():
            p.unlink()

def load_done_rows():
    """Resume: age shesh howa row gulo (file_path -> row). API ERROR row abar chalano hobe."""
    _, jl, _ = _paths()
    done = {}
    if jl.exists():
        for ln in jl.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except Exception:
                continue                      # crash-e adha lekha line skip
            if r.get("file_path"):
                done[r["file_path"]] = r      # ekoi file-er ekadhik entry thakle shesh-tai
    return {k: v for k, v in done.items() if v.get("status") != STATUS_ERR}

def save_report(rows):
    out = Path(OUTPUT_FOLDER)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).reindex(columns=REPORT_COLS)
    for c in df.columns:
        df[c] = df[c].map(_xl)
    df.to_csv(out / "verification_report.csv", index=False, encoding="utf-8-sig")
    xlsx = out / "verification_report.xlsx"
    try:
        from openpyxl.styles import PatternFill, Alignment, Font
        from openpyxl.utils import get_column_letter
        ocr = pd.DataFrame({"file": [r["file"] for r in rows],
                            "status": [r["status"] for r in rows],
                            "ocr_text": [_xl((r.get("ocr_text") or ""))[:30000] for r in rows]})
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="Results", index=False)
            s1 = df["status"].value_counts().rename_axis("status").reset_index(name="count")
            s1.to_excel(xw, sheet_name="Summary", index=False)
            if df["cert_type"].notna().any():
                pd.crosstab(df["cert_type"], df["status"]).to_excel(xw, sheet_name="Summary", startrow=len(s1) + 3)
            ocr.to_excel(xw, sheet_name="OCR_Text", index=False)

            ws = xw.sheets["Results"]
            colors = {STATUS_YES: "C6EFCE", STATUS_NO: "FFC7CE", STATUS_NEI: "FFEB9C", STATUS_ERR: "D9D9D9"}
            sc, dc = REPORT_COLS.index("status") + 1, REPORT_COLS.index("details") + 1
            for r in range(2, ws.max_row + 1):
                col = colors.get(ws.cell(r, sc).value)
                if col:
                    for k in range(1, ws.max_column + 1):
                        ws.cell(r, k).fill = PatternFill("solid", start_color=col, end_color=col)
                ws.cell(r, dc).alignment = Alignment(wrap_text=True, vertical="top")
            widths = {"file": 40, "cert_type": 9, "status": 30, "details": 90, "reference": 26, "cert_enrolment": 14,
                      "cert_name": 28, "cert_firm": 30, "cert_practice": 14, "api_enrolment": 14, "api_name": 28,
                      "api_firm": 34, "api_practice": 26, "name_score": 10, "firm_score": 10, "extract_method": 28,
                      "seconds": 9, "file_path": 60}
            for i, cname in enumerate(REPORT_COLS, 1):
                ws.column_dimensions[get_column_letter(i)].width = widths.get(cname, 16)
                ws.cell(1, i).font = Font(bold=True)
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            wo = xw.sheets["OCR_Text"]
            wo.column_dimensions["A"].width = 40; wo.column_dimensions["B"].width = 30; wo.column_dimensions["C"].width = 120
    except PermissionError:
        print("WARNING: verification_report.xlsx Excel-e khola ache, save kora gelo na (CSV/log/jsonl save hoyeche). Excel bondho kore abar chalao.")
    return df

def copy_flagged(rows):
    targets = {STATUS_NO: "Flagged_Incorrect", STATUS_NEI: "Flagged_Not_Enough_Info"}
    for sub in targets.values():
        shutil.rmtree(Path(OUTPUT_FOLDER) / sub, ignore_errors=True)    # purono copy muche notun kore banabe
    for r in rows:
        sub = targets.get(r["status"])
        if not sub:
            continue
        d = Path(OUTPUT_FOLDER) / sub
        d.mkdir(parents=True, exist_ok=True)
        src = Path(r["file_path"])
        if not src.exists():
            continue
        dst, n = d / src.name, 1
        while dst.exists():                      # same naam-er file alada folder theke ashle
            dst = d / f"{src.stem}_{n}{src.suffix}"
            n += 1
        shutil.copy2(src, dst)

# %%
# Cell 12 – RUN  (test = 1ta file | full = sob file)
def _free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

def run_test(path=None):
    check_gpu(REQUIRE_GPU)
    if not path:
        path = TEST_FILE or next(iter(list_inputs(PDF_FOLDER)), None)
    if not path or not Path(path).exists():
        print(f"Test file paoa jayni: {path!r}  (PDF_FOLDER = {PDF_FOLDER})")
        return
    path = Path(path)
    print(f"TEST file: {path}\n")
    ctype, det_text = detect_cert_type(path)
    print("Detected type  :", ctype)
    if ctype == "CMA":
        print("Extracted      :", cma_extract(path))
    else:
        cert, _, method = extract_from_pdf(path)
        print("Extract method :", method)
        print("Extracted      :", cert)
    print("\n----- PaddleOCR-VL text (line by line) -----")
    print(det_text[:2000])
    dbg = save_debug_image(path, Path(OUTPUT_FOLDER) / "vl_debug.png")
    if dbg:
        print(f"\n(debug image: {dbg} — oriented page + line box)")
    print("\n----- Final verification -----")
    print(row_text(verify_pdf(path)))
    print("Test shesh. Sob file chalate:  python icab_verifier.py full")

def run_full():
    out = Path(OUTPUT_FOLDER)
    out.mkdir(parents=True, exist_ok=True)
    files = list_inputs(PDF_FOLDER)
    if not files:
        print(f"Kono PDF/image paoa jayni: {PDF_FOLDER}")
        return
    check_gpu(REQUIRE_GPU)
    get_vl()                                    # model load ekhanei — fail hole 700 file-e silent error hobe na

    if RESUME:
        done = load_done_rows()
    else:
        reset_outputs()
        done = {}
    by_path = {k: v for k, v in done.items()}
    pos = {str(f): n for n, f in enumerate(files, 1)}
    todo = [f for f in files if str(f) not in by_path]
    print(f"{len(files)} ta file paoa gese | age shesh: {len(files) - len(todo)} | ekhon cholbe: {len(todo)}\n")

    t0 = time.time()
    for i, f in enumerate(todo, 1):
        try:
            row = verify_pdf(f)
        except Exception as e:                  # 1ta file-er jonno puro run jeno na thame
            clear_pdf_cache(f)
            _free_gpu()
            row = new_row(f)
            row.update(status=STATUS_NEI, details=f"Unexpected error: {type(e).__name__}: {e}")
        by_path[str(f)] = row
        txt = row_text(row, pos[str(f)], len(files))
        print(txt)
        append_row(row, txt)
        if i % 25 == 0 or i == len(todo):
            avg = (time.time() - t0) / i
            print(f"--- {i}/{len(todo)} done | avg {avg:.1f}s/file | ETA ~{avg * (len(todo) - i) / 60:.0f} min ---\n")
            save_report([by_path[str(x)] for x in files if str(x) in by_path])

    rows = [by_path[str(f)] for f in files if str(f) in by_path]
    df = save_report(rows)
    if COPY_FLAGGED:
        copy_flagged(rows)

    print("=" * 70)
    print(df["status"].value_counts().to_string())
    print("-" * 70)
    if df["cert_type"].notna().any():
        print(pd.crosstab(df["cert_type"], df["status"]).to_string())
    print("=" * 70)
    print(f"Excel   : {out / 'verification_report.xlsx'}   (+ .csv)")
    print(f"Full log: {out / 'verification_log.txt'}   |   {out / 'results_full.jsonl'}")
    if COPY_FLAGGED:
        print(f"Flagged : {out}/Flagged_Incorrect  &  Flagged_Not_Enough_Info")
    flagged = df[df["status"] != STATUS_YES][["file", "cert_type", "status", "details"]]
    if len(flagged):
        pd.set_option("display.max_colwidth", 200)
        print("\nYES na howa file gulo:")
        print(flagged.to_string(index=False))

def _cli_args():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]       # Jupyter kernel-er argv (-f ...) ignore hoy
    if args and args[0].lower() in ("test", "full"):
        return args[0].lower(), (args[1] if len(args) > 1 else None)
    return None, None

def main():
    mode, arg = _cli_args()
    mode = mode or MODE
    if mode == "full":
        run_full()
    else:
        run_test(arg)

if __name__ == "__main__":
    main()
