# Provenance and licences of third-party assets

Each entry below was checked against its canonical source **before** anything was downloaded.
Allowed licences: Apache-2.0, MIT, BSD, CC-BY, CC0. Copyleft (GPL/AGPL), share-alike (CC BY-SA)
and non-commercial licences are excluded.

## Datasets

### T-LESS (BOP format): pinned evaluation and distillation source

| Field | Value |
|---|---|
| Licence | **CC BY 4.0** |
| Licence sources | BOP datasets page `https://bop.felk.cvut.cz/datasets/` (T-LESS: CC BY 4.0); Hugging Face card `https://huggingface.co/datasets/bop-benchmark/tless` (`license: cc-by-4.0`) |
| Citation | Hodaň et al., *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*, WACV 2017 |
| Hub repository | `bop-benchmark/tless` @ revision `5fd309a04476a842d93abfb584fba9ee7caecdf1` |
| `tless_test_primesense_all.zip` | 8,330,530,161 bytes, SHA-256 `ee2cbf634158cf940383247b45ab663cd6bd9dbe79e45f90eabd79aed5a04f9c` |
| `tless_models.zip` | 33,468,762 bytes, SHA-256 `6a29c59766b8d2af05e62e71739f0ca7243ad81bc3c7f9a24925504a8cb37928` |
| `tless_base.zip` | 49,597 bytes, SHA-256 `dd70ca884b7c471a530a952f70c5ab2c212f3d2c2f371be86397442b97d70a7e` |
| Content used | 20 real test scenes (Primesense Carmine 1.09 RGB-D, 720×540), metric depth, GT 6D poses, visible masks; CAD `models_eval` only for depth/pose verification |
| Pins in code | `src/rgbd_lab/data/tless.py` (downloads fail on any SHA-256 mismatch) |
| Attribution | Required by CC BY 4.0: credit the T-LESS authors (citation above) wherever derived results are published. |

### Excluded candidates (licence check)

| Dataset | Licence found on canonical page | Decision |
|---|---|---|
| LM-O, HOPE, TUD-L, HANDAL | CC BY-SA 4.0 | excluded (share-alike) |
| IPD | CC BY-SA 4.0 on BOP page (HF card says CC BY 4.0; canonical page wins) | excluded |
| XYZ-IBD, ITODD, TYO-L | non-commercial | excluded |
| YCB-Video | MIT | permissive reserve, not used in R0 |
| HB (HomebrewedDB) | CC0 1.0 | permissive reserve, not used in R0 |

## Model checkpoints

### SAM 2.1 Hiera-Large: Teacher

| Field | Value |
|---|---|
| Licence | **Apache-2.0** (model card and code repository `LICENSE`) |
| Hub repository | `facebook/sam2.1-hiera-large` @ revision `665f8e2ad61cf5f53d65644ff27c8ee525124610` |
| Checkpoint used | `sam2.1_hiera_large.pt`, SHA-256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` (verified at load time in `benchmarks/colab/r0_baselines.py`) |
| Code | `https://github.com/facebookresearch/sam2` @ `2b90b9f5ceec907a1c18123530e92e794ad901a4` (Apache-2.0; the demo front-end's separate licences are not used) |

### Gate R1 edge candidates (licence verified 2026-12-04, before download)

The licence was checked on the canonical pages before any download. The pins below were taken
at first download (2026-12-04); `benchmarks/colab/r1_edge.py` refuses to load a file whose
SHA-256 differs (pins in `src/rgbd_lab/baselines/edge_candidates.py`).

| Candidate | Weights licence | Code licence | Sources checked | Notes |
|---|---|---|---|---|
| EfficientViT-SAM L0 / L1 (`efficientvit_sam_l0.pt`, `efficientvit_sam_l1.pt`, 512×512 input) | **Apache-2.0** (Hugging Face `mit-han-lab/efficientvit-sam` licence header; no use restriction stated on the card or in the README) | **Apache-2.0** (`github.com/mit-han-lab/efficientvit` `LICENSE`) | GitHub README and `LICENSE`, `applications/efficientvit_sam/README.md`, Hugging Face model card | The README states the weights were distilled from SAM ViT-H and trained on SA-1B. The SAM 2.1 Teacher has the same origin; neither dataset's images are used or redistributed here. The upstream repo is unmaintained since 2025-09-05, so a commit is pinned at first use. |
| RF-DETR-Seg Nano / Small (`rfdetr` package classes `RFDETRSegNano`, `RFDETRSegSmall`) | **Apache-2.0**. The README licence table lists "RF-DETR-Seg, every size (Nano through 2XLarge)" as Apache 2.0, and the segmentation docs agree. | **Apache-2.0** (`github.com/roboflow/rf-detr` `LICENSE`) | GitHub README and `LICENSE`, `rfdetr.roboflow.com` segmentation docs | The PML 1.0 licence covers only *detection* Atto/Femto/Pico/XL/2XL (`rfdetr[plus]`) and NAS models; none of these are used, and `rfdetr[plus]` is never installed. The models are COCO-pretrained class-specific segmenters, and are evaluated class-agnostically. |

| File | Source | SHA-256 |
|---|---|---|
| `efficientvit_sam_l0.pt` (139,410,184 bytes) | `mit-han-lab/efficientvit-sam` @ `a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68` (card tag `license:apache-2.0`) | `c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8` |
| `efficientvit_sam_l1.pt` (190,916,834 bytes) | same revision | `fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b` |
| `rf-detr-seg-nano.pt` | `https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth` (upstream MD5 `9995497791d0ff1664a1d9ddee9cfd20`, matched) | `a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b` |
| `rf-detr-seg-small.pt` | `https://repo.roboflow.com/rfdetr/rf-detr-seg-s-ft.pth` (upstream MD5 `0a2a3006381d0c42853907e700eadd08`, matched) | `6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3` |

Code pins (installed with `--no-deps` on Colab so its torch stays untouched):
`efficientvit` @ `de7d7733cc0329f391b33f1f459271562ec27bd5` (Apache-2.0),
`segment-anything` @ `dca509fe793f601edb92606367a655c15ac00fdf` (Apache-2.0),
`rfdetr` @ `76ec898742bd56e9eee656800fdf2c6f7791d73e` (Apache-2.0). Their import-time helpers are
permissive (checked in each wheel's metadata): omegaconf (BSD), antlr4-python3-runtime (BSD),
timm (Apache-2.0), einops (MIT), onnx (Apache-2.0), onnxsim (MIT AND (Apache-2.0 OR
BSD-2-Clause)), pyDeprecate (Apache-2.0), supervision (MIT), defusedxml (PSF licence).

No Ultralytics / YOLO code or weights are used anywhere in this repository.

## Libraries (workstation, CPU-only)

| Library | Version | Licence |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (declared `License-Expression`; main code BSD-3-Clause, bundled parts under the others) |
| scipy | 1.18.1 | BSD-3-Clause |
| pillow | 13.0.0 | MIT-CMU (HPND) |
| torch (CPU wheel) | 2.15.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib (declared `License-Expression`; main code BSD-3-Clause, bundled third-party parts under the others) |
| huggingface_hub (Colab only) | Colab runtime version, logged per artifact | Apache-2.0 |
| hydra-core, iopath (SAM 2 dependencies, Colab only) | Colab runtime version | MIT |

Corrected 2026-12-07 (R4 audit) from each installed wheel's declared licence metadata: the numpy and
torch rows previously listed only their main licence. Zlib, BSL-1.0, ISC, 0BSD and pillow's MIT-CMU
(HPND) are permissive but outside the project's list (Apache-2.0, MIT, BSD, CC-BY, CC0). The owner
accepted them on 2026-12-07, together with typing-extensions (PSF-2.0), pathspec (MPL-2.0, used
only through the type checker) and matplotlib's own licence (plots extra only). The audit
record lists them under `licences.flagged`; none is copyleft or non-commercial.

Exact versions resolved for the workstation are pinned in `uv.lock`. Colab artifacts record their
runtime versions in each artifact's `provenance` block.

## R2 training stack (licence verified 2026-12-05, before any install; provisional, draft brief `rgbd-r2`)

The student is RF-DETR-Seg, with the weights already pinned in the R1 section above. Training uses
the vendor trainer, which needs the package's `train` extra. Every package below was checked on
PyPI metadata; where the metadata carries no licence, the GitHub repository licence was used.
The `loggers` extra (wandb, mlflow, clearml) and the `cuda` extra (transformer-engine) are not installed.

| Package (version constraint from `rfdetr[train]`) | Licence | Source |
|---|---|---|
| pytorch_lightning (>=2.6,<3, not 2.6.2/2.6.3) | Apache-2.0 | PyPI |
| lightning-utilities (dependency of the above) | Apache-2.0 | PyPI |
| peft | Apache-2.0 | PyPI |
| torchmetrics[detection] (>=1.8.2,<1.9.0) | Apache-2.0 | PyPI |
| hotcoco (>=1.2.1,<1.3) | MIT | PyPI |
| faster-coco-eval (>=1.7.2) | Apache-2.0 | GitHub `MiXaiLL76/faster_coco_eval` |
| ultrafast-pycocotools (>=0.1.13,<0.2) | BSD-2-Clause | PyPI |
| vernier (>=0.6.0,<0.7) | MIT OR Apache-2.0 | PyPI |
| pycocotools | BSD (FreeBSD) | PyPI |
| scipy | BSD-3-Clause | PyPI |
| simplejpeg (>=1.9,<2) | MIT | PyPI |
| torch-hungarian (>=0.1.0,<0.2.0) | Apache-2.0 | GitHub `Borda/torch-hungarian` |
| roboflow | Apache-2.0 | PyPI |

Exact installed versions are written to a pip freeze file next to each R2 artifact on the VM.

The default training augmentation (horizontal flip) runs through `albumentations`, from RF-DETR's
`augment` extra. That needs these packages, also checked on PyPI metadata on 2026-12-05:

| Package | Licence | Note |
|---|---|---|
| albumentations (pinned `==2.0.8`) | MIT | The last release of the original package. Never `albumentationsx`, which is AGPL-3.0 or commercial. |
| albucore (`==0.0.24`, pinned by the above) | MIT | |
| simsimd, stringzilla (albucore dependencies) | Apache-2.0 | |
| opencv-python-headless | Apache-2.0 | |
| pyarrow (vernier dependency) | Apache-2.0 | |
| kornia (not installed: GPU augmentation stays off) | Apache-2.0 | |

## R3 edge stack (licence verified 2026-12-06, before install; brief `rgbd-r3` approved)

Workstation dependency group `edge` (CPU only: Triton interpreter tests, ONNX export and ONNX
Runtime parity dry runs). The Colab L4/A100 VMs already ship `triton` and `torchao`
(`artifacts/r2/pip_freeze_l4.txt`); exact versions are frozen next to every R3 artifact.

| Package | Licence | Source checked |
|---|---|---|
| triton | MIT | PyPI metadata; GitHub `triton-lang/triton` licence (MIT) |
| onnx | Apache-2.0 | PyPI licence expression; GitHub `onnx/onnx` (Apache-2.0) |
| onnxscript | MIT | PyPI metadata |
| onnx-ir (onnxscript dependency) | Apache-2.0 | PyPI licence expression |
| onnxruntime / onnxruntime-gpu | MIT | PyPI classifier |
| protobuf | BSD-3-Clause | PyPI metadata |
| ml-dtypes | Apache-2.0 | PyPI licence expression |
| flatbuffers | Apache-2.0 | PyPI classifier |
| torchao (VM only) | BSD-3-Clause | licence text in GitHub `pytorch/ao` (`LICENSE`), read 2026-12-06 |

### R3 System 2 VLM (licence verified 2026-12-06, before download)

| Model | Revision | Licence | Weights |
|---|---|---|---|
| `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | Apache-2.0 (model card metadata and README front matter; not gated) | `model.safetensors`, 4,255,140,312 bytes, SHA-256 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0` |

Loaded on the VM with `transformers` (Apache-2.0) at the pinned revision; the hash is re-checked
after download.
