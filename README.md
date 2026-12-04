# Object-Detector

How much do small real-time detectors (YOLOv8n, YOLO11n, YOLO11s) lose when the camera image gets bad, and can cheap classical image restoration in front of the detector win any of it back?

I wanted a straight answer to this for outdoor/CCTV-style feeds, where noise, low light, haze, motion blur and heavy JPEG compression are normal, and where you can't retrain a model for every camera. So this repo has:

- 5 corruptions at 5 severity levels (`objdet/corruptions.py`)
- a gated restoration step: cheap no-reference estimators decide whether to denoise or dehaze, and do nothing otherwise (`objdet/restore.py`)
- my own VOC-protocol mAP evaluation, with tests (`objdet/metrics.py`)
- the benchmark, calibration and plotting scripts, plus the raw results (`scripts/`, `results/`)
- `detect.py`, a normal detection demo for images, videos, webcams and RTSP streams, with ByteTrack tracking, line counting and an optional `--restore` flag

All the numbers below come from `results/benchmark.csv`, produced by the scripts in this repo on CPU.

## Setup of the experiment

- Models: COCO-pretrained `yolov8n`, `yolo11n`, `yolo11s` from Ultralytics, 640 px input, conf 0.001, NMS IoU 0.7.
- Data: 500 images from PASCAL VOC 2007 test (fixed random subset, `seed=0`). The models never saw VOC during training, so this is a held-out set. The 20 VOC classes are mapped from their COCO names (couch -> sofa, tv -> tvmonitor, ...). Every other COCO class is dropped.
- Metric: mAP@[.5:.95] (COCO-style IoU range) and mAP@.5, computed with the VOC rules (difficult objects ignored, all-point interpolation).
- Corruptions: Gaussian noise, motion blur and JPEG follow the ImageNet-C idea [1]. Low light is simulated physically (lower exposure, Poisson shot noise + read noise, camera gamma). Haze uses the atmospheric scattering model with transmission dropping towards the top of the frame. Severities 1, 3 and 5 were run. Each image gets its own fixed random seed, so the corrupted set is the same every run.
- Restoration thresholds and denoising strength were tuned on 200 and 80 other VOC07 test images that are not in the 500-image evaluation subset (`scripts/calibrate_gates.py`, `scripts/sweep_denoise.py`).

## Results

![mAP vs severity](results/figures/degradation.png)

mAP@[.5:.95], mean over severities 1/3/5. rPC is the mean corrupted mAP divided by clean mAP, the "relative performance under corruption" from [2].

| model | clean | Gaussian noise | Motion blur | JPEG | Low light | Haze | mean corrupted | rPC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 0.628 | 0.420 | 0.283 | 0.275 | 0.274 | 0.577 | 0.366 | 0.58 |
| yolo11n | 0.658 | 0.449 | 0.323 | 0.299 | 0.294 | 0.604 | 0.394 | 0.60 |
| yolo11s | 0.700 | 0.567 | 0.386 | 0.346 | 0.371 | 0.688 | 0.472 | 0.67 |

What I took from this:

1. The nano models keep only about 60% of their clean accuracy once the image is degraded. YOLO11n beats YOLOv8n everywhere, by about the same margin it has on clean images. Its relative drop is the same (rPC 0.60 vs 0.58).
2. The bigger model also drops less in relative terms. YOLO11s keeps 67% of clean mAP, and at noise severity 5 it scores 0.420 against 0.238 for YOLO11n. If a camera is noisy, moving up one model size gives you much more than any preprocessing I tried.
3. Motion blur, JPEG and low light are the worst. At severity 5 all three models are close to zero on JPEG (0.072 to 0.083) and low light (0.007 to 0.036).
4. Haze barely matters for YOLO11s (0.700 -> 0.677 at severity 5) but costs the nano models 10 points.

### Does restoration help? (yolo11n)

![restoration gain](results/figures/restoration_gain.png)

| condition | raw | restored | change | restore ms/img | fired |
|---|---|---|---|---|---|
| clean | 0.658 | 0.652 | -0.6 | 103 | denoise 28%, dehaze 16% |
| Gaussian noise 1 | 0.613 | 0.611 | -0.3 | 321 | denoise 100%, dehaze 12% |
| Gaussian noise 3 | 0.497 | 0.491 | -0.6 | 321 | denoise 100%, dehaze 5% |
| Gaussian noise 5 | 0.238 | 0.279 | +4.1 | 319 | denoise 100% |
| Motion blur 1 | 0.603 | 0.602 | -0.1 | 64 | dehaze 26%, denoise 16% |
| Motion blur 3 | 0.273 | 0.266 | -0.7 | 65 | dehaze 34%, denoise 15% |
| Motion blur 5 | 0.093 | 0.091 | -0.3 | 67 | dehaze 41%, denoise 15% |
| JPEG 1 | 0.508 | 0.499 | -0.9 | 64 | dehaze 18%, denoise 16% |
| JPEG 3 | 0.315 | 0.306 | -0.8 | 63 | dehaze 19%, denoise 16% |
| JPEG 5 | 0.076 | 0.072 | -0.4 | 64 | dehaze 20%, denoise 16% |
| Low light 1 | 0.580 | 0.575 | -0.5 | 279 | denoise 85%, dehaze 3% |
| Low light 3 | 0.295 | 0.292 | -0.3 | 322 | denoise 100% |
| Low light 5 | 0.007 | 0.008 | +0.1 | 305 | denoise 100% |
| Haze 1 | 0.641 | 0.647 | +0.6 | 85 | dehaze 89%, denoise 17% |
| Haze 3 | 0.619 | 0.648 | +2.9 | 84 | dehaze 100%, denoise 14% |
| Haze 5 | 0.551 | 0.639 | +8.8 | 70 | dehaze 100%, denoise 11% |

Mostly, no. Dark-channel dehazing is the one clear win: +8.8 points at haze 5, which brings YOLO11n back to within 2 points of its clean score. Non-local means helps only for very heavy noise (+4.1 at severity 5). Everywhere else the change is under one point, usually slightly negative, and it costs 60 to 320 ms per image on CPU, while YOLO11n itself takes about 80 ms.

The gates also fire on clean images: 28% get denoised (about half of them only because they are darker than the low-light threshold) and 16% get dehazed. The cost of that is small, -0.6 mAP.

### Two things that made it worse

| corruption | severity | raw | default restore | variant | variant mAP |
|---|---|---|---|---|---|
| Low light | 1 | 0.580 | 0.575 | gamma lift + denoise | 0.507 |
| Low light | 3 | 0.295 | 0.292 | gamma lift + denoise | 0.117 |
| Low light | 5 | 0.007 | 0.008 | gamma lift + denoise | 0.002 |
| Motion blur | 1 | 0.603 | 0.602 | unsharp mask | 0.589 |
| Motion blur | 3 | 0.273 | 0.266 | unsharp mask | 0.256 |
| Motion blur | 5 | 0.093 | 0.091 | unsharp mask | 0.086 |

Brightening dark images was my first idea and it is the worst one. At low light severity 3 it drops mAP from 0.295 to 0.117. The brightened image looks better to me but it amplifies the shot noise, and the detector handles a dark, less noisy image better than a bright, very noisy one. Sharpening blurred images does the same thing on a smaller scale. Both are kept as switches (`Gates(lift_dark=True)`, `Gates(sharpen_blur=True)`) so the numbers can be reproduced.

The denoising strength mattered more than I expected. My first version used a strength that looked right to the eye, and on low-light images it did worse than no denoising at all. The calibration sweep (`results/denoise_sweep.json`) found that weaker filtering than what looks best to a person is better for the detector.

![examples](results/figures/examples.jpg)

(Hand-picked image, only to show what the corruptions look like. Top: corrupted, bottom: after restoration. conf 0.3.)

## How the restoration works

`restore()` in `objdet/restore.py`:

1. Mean luminance below 0.31 -> treat it as a low-light frame and run non-local means [5] with h = 0.5 x estimated noise. No brightening.
2. Otherwise, median of the dark channel above 0.25 -> dehaze with the dark channel prior [3], with a guided filter [4] to refine the transmission map.
3. Noise estimate above 5.45 -> non-local means with h = 0.7 x estimated noise.

The noise estimate is Immerkaer's fast method [6], but averaged only over the flattest 50% of pixels. The original version reads texture as noise: on clean VOC images its 90th percentile (9.2) was higher than the median for the lightest noise level (8.6), and in an early test the gate fired on about a third of clean images. With the edge mask those two numbers become 5.2 and 7.4, and the noise gate separates clean from noisy calibration images with 0.987 balanced accuracy (`results/gate_calibration.json`).

## Running it

Python 3.10+. On Windows (PowerShell):

```powershell
git clone https://github.com/Aranya2801/Object-Detector.git
cd Object-Detector
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

On Linux/macOS, use `source venv/bin/activate` instead. Weights (`yolo11n.pt` etc.) download automatically on first use.

### Demo

```bash
python detect.py --source path/to/image.jpg
python detect.py --source path/to/folder --save out/ --no-view
python detect.py --source 0 --track                    # webcam
python detect.py --source traffic.mp4 --track --classes person car --line 0,400,1280,400 --save out.mp4
python detect.py --source night.mp4 --restore --show-restored
```

`--line` counts tracked objects that cross the segment, once per track id and direction, using the bottom centre of the box. Press `q` to quit the video window.

### Reproducing the benchmark

Get VOC2007 test (about 440 MB) into `data/`:

```powershell
mkdir data
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip -OutFile data\voc07test.zip
Expand-Archive data\voc07test.zip -DestinationPath data
```

(On Linux: `curl -L -o data/voc07test.zip <same url> && unzip data/voc07test.zip -d data`.)

Then:

```bash
python scripts/calibrate_gates.py          # ~1.5 min, writes results/gate_calibration.json
python scripts/sweep_denoise.py            # ~13 min, writes results/denoise_sweep.json
python scripts/run_benchmark.py --weights yolo11n.pt --restore
python scripts/run_benchmark.py --weights yolov8n.pt yolo11s.pt
python scripts/run_benchmark.py --modes lift --corruptions low_light
python scripts/run_benchmark.py --modes sharpen --corruptions motion_blur
python scripts/make_figures.py --examples
```

The whole thing took about 2 hours on a 2-core CPU. Predictions are cached in `results/preds/`, so an interrupted run continues where it stopped. If you change the restoration code, delete the matching cache files first.

## Layout

```
objdet/
  corruptions.py   5 corruptions x 5 severities, deterministic per image
  restore.py       estimators + gated denoise / dehaze
  metrics.py       IoU, AP, mAP (VOC rules)
  voc.py           VOC07 parsing, COCO -> VOC class map
  detector.py      wrapper around an Ultralytics model
  counter.py       line-crossing counter for tracked objects
scripts/           calibration, sweep, benchmark, figures
tests/             pytest, no GPU or dataset needed
results/           csv/json results and figures
detect.py          demo CLI
```

## Limitations

- The corruptions are synthetic. Real night footage has motion blur, compression and noise all at once, and real haze depends on actual depth, not image row.
- 500 images and one seed. I didn't compute confidence intervals, so differences under about one mAP point shouldn't be read as real.
- VOC has 20 classes, so this says nothing about the other 60 COCO classes.
- The thresholds were calibrated on the same synthetic corruptions they are tested on (different images, same corruption code). On real cameras the gates would need recalibrating.
- CPU timings only.

The obvious next step is to fine-tune the detector on corrupted images instead of fixing the pixels, and compare that against the restoration numbers here.

## References

1. D. Hendrycks and T. Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019.
2. C. Michaelis et al. Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming. arXiv:1907.07484, 2019.
3. K. He, J. Sun and X. Tang. Single Image Haze Removal Using Dark Channel Prior. CVPR 2009.
4. K. He, J. Sun and X. Tang. Guided Image Filtering. ECCV 2010.
5. A. Buades, B. Coll and J.-M. Morel. A Non-Local Algorithm for Image Denoising. CVPR 2005.
6. J. Immerkaer. Fast Noise Variance Estimation. Computer Vision and Image Understanding, 64(2), 1996.
7. M. Everingham et al. The PASCAL Visual Object Classes (VOC) Challenge. IJCV, 2010.
8. Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV 2022.
9. Ultralytics YOLO, https://github.com/ultralytics/ultralytics

## License

AGPL-3.0, because the detector code depends on Ultralytics, which is AGPL-3.0.
