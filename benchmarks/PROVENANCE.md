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

### Gate R1 edge candidates (licence verified 2026-12-04; nothing downloaded yet)

The licence was checked on the canonical pages before any download. The exact Hub or release
revision and file SHA-256 are added here at first download, and each runner checks the SHA-256
at load time.

| Candidate | Weights licence | Code licence | Sources checked | Notes |
|---|---|---|---|---|
| EfficientViT-SAM L0 / L1 (`efficientvit_sam_l0.pt`, `efficientvit_sam_l1.pt`, 512×512 input) | **Apache-2.0** (Hugging Face `mit-han-lab/efficientvit-sam` licence header; no use restriction stated on the card or in the README) | **Apache-2.0** (`github.com/mit-han-lab/efficientvit` `LICENSE`) | GitHub README and `LICENSE`, `applications/efficientvit_sam/README.md`, Hugging Face model card | The README states the weights were distilled from SAM ViT-H and trained on SA-1B. The SAM 2.1 Teacher has the same origin; neither dataset's images are used or redistributed here. The upstream repo is unmaintained since 2025-09-05, so a commit is pinned at first use. |
| RF-DETR-Seg Nano / Small (`rfdetr` package classes `RFDETRSegNano`, `RFDETRSegSmall`) | **Apache-2.0**. The README licence table lists "RF-DETR-Seg, every size (Nano through 2XLarge)" as Apache 2.0, and the segmentation docs agree. | **Apache-2.0** (`github.com/roboflow/rf-detr` `LICENSE`) | GitHub README and `LICENSE`, `rfdetr.roboflow.com` segmentation docs | The PML 1.0 licence covers only *detection* Atto/Femto/Pico/XL/2XL (`rfdetr[plus]`) and NAS models; none of these are used, and `rfdetr[plus]` is never installed. The models are COCO-pretrained class-specific segmenters, and are evaluated class-agnostically. |

No Ultralytics / YOLO code or weights are used anywhere in this repository.

## Libraries (workstation, CPU-only)

| Library | Version | Licence |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause |
| scipy | 1.18.1 | BSD-3-Clause |
| pillow | 13.0.0 | MIT-CMU (HPND) |
| torch (CPU wheel) | 2.15.0+cpu | BSD-3-Clause |
| huggingface_hub (Colab only) | Colab runtime version, logged per artifact | Apache-2.0 |
| hydra-core, iopath (SAM 2 dependencies, Colab only) | Colab runtime version | MIT |

Exact versions resolved for the workstation are pinned in `uv.lock`. Colab artifacts record their
runtime versions in each artifact's `provenance` block.
