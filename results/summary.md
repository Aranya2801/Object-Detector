## mAP@[.5:.95] per corruption (mean over severities 1, 3, 5)

| model | clean | Gaussian noise | Motion blur | JPEG | Low light | Haze | mean corrupted | rPC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 0.628 | 0.420 | 0.283 | 0.275 | 0.274 | 0.577 | 0.366 | 0.58 |
| yolo11n | 0.658 | 0.449 | 0.323 | 0.299 | 0.294 | 0.604 | 0.394 | 0.60 |
| yolo11s | 0.700 | 0.567 | 0.386 | 0.346 | 0.371 | 0.688 | 0.472 | 0.67 |

## yolo11n, raw vs gated restoration (mAP@[.5:.95])

| condition | raw | restored | change | restore ms/img | fired |
|---|---|---|---|---|---|
| clean | 0.658 | 0.652 | -0.6 | 103 | denoise 28%, dehaze 16% |
| Gaussian noise 1 | 0.613 | 0.611 | -0.3 | 321 | denoise 100%, dehaze 12% |
| Gaussian noise 3 | 0.497 | 0.491 | -0.6 | 321 | denoise 100%, dehaze 5% |
| Gaussian noise 5 | 0.238 | 0.279 | +4.1 | 319 | denoise 100%, dehaze 0% |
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

## Ablations that hurt (yolo11n, mAP@[.5:.95])

| corruption | severity | raw | default restore | variant | variant mAP |
|---|---|---|---|---|---|
| Low light | 1 | 0.580 | 0.575 | gamma lift + denoise | 0.507 |
| Low light | 3 | 0.295 | 0.292 | gamma lift + denoise | 0.117 |
| Low light | 5 | 0.007 | 0.008 | gamma lift + denoise | 0.002 |
| Motion blur | 1 | 0.603 | 0.602 | unsharp mask | 0.589 |
| Motion blur | 3 | 0.273 | 0.266 | unsharp mask | 0.256 |
| Motion blur | 5 | 0.093 | 0.091 | unsharp mask | 0.086 |
