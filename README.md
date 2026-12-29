# Number Plate Recognition with TrOCR

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZackWarn/Number-Plate-TrOCR/blob/main/ANPR_gradio.ipynb)

An image-based automatic number plate recognition (ANPR) prototype for Indian vehicle plates. It combines object detection, image enhancement, and OCR in a small Gradio interface.

> **Project status:** Prototype / learning project. Recognition results are not guaranteed and should be checked by a person. This repository contains the Colab notebook and example input/output images; it does not include a test dataset, benchmark results, or trained model weights.

## What it does

The notebook provides a Gradio interface for uploading a vehicle image. After upload, it processes the image through these steps:

```text
Uploaded image
    -> convert image to OpenCV format
    -> measure brightness and enhance (Zero-DCE or CLAHE)
    -> detect plate regions with YOLOv11
    -> crop each detected plate
    -> recognize characters with TrOCR
    -> clean text and check basic Indian plate format
    -> return annotated image and results in Gradio
```

### Preprocessing and recognition details

- **Image conversion:** The uploaded image is converted from RGB to OpenCV's BGR format for processing.
- **Brightness-aware enhancement:** The notebook calculates the mean brightness of the grayscale image. Below `50`, it uses Zero-DCE, a deep-learning method for brightening low-light images, if its pretrained weights loaded successfully. Otherwise, and for brightness below `100`, it applies CLAHE (Contrast Limited Adaptive Histogram Equalization), which improves local contrast while limiting excessive contrast amplification. At `100` or above, it also applies CLAHE. If Zero-DCE weights are unavailable, the pipeline falls back to CLAHE. These are alternative enhancement paths selected by brightness, not two stages applied one after another.
- **Plate detection:** YOLOv11 runs on the enhanced image with a detection threshold of `0.45`. Each detected bounding box is clipped to the image boundaries and used to crop a plate region.
- **Text recognition:** Each crop is converted to RGB and passed to the pretrained `microsoft/trocr-large-printed` model to generate text.
- **Cleanup and display:** The recognized text is cleaned, checked against a basic Indian plate-format rule, and drawn with the detection result on an annotated image. Gradio returns that image and a results table.

**Enhancement experiments:** ESRGAN upscaling and histogram-based enhancement were also explored during development, but did not produce the expected improvement for this project, so they were left out of the current pipeline. The active workflow uses Zero-DCE for sufficiently dark images when its weights are available, and CLAHE otherwise.

### Pipeline diagram

![Diagram showing the image preprocessing, enhancement, plate detection, OCR, and result-display stages](assets/pipeline.svg)

## Demo

The app is built and launched from [`ANPR_gradio.ipynb`](ANPR_gradio.ipynb). The notebook uses `demo.launch(share=True)`, which creates a temporary Gradio sharing link when run. That link is not a permanent deployment.

## Run in Google Colab

1. Open [`ANPR_gradio.ipynb`](ANPR_gradio.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another GPU, if available).
3. Run the notebook cells from top to bottom. The first cell installs the Python dependencies.
4. Upload a vehicle image in the Gradio interface and inspect the annotated image and recognized-plate table.

The notebook selects CUDA when available and otherwise falls back to CPU; inference may be considerably slower on CPU. On first run, it downloads the YOLO detector and TrOCR model. Zero-DCE weights are also downloaded when the notebook can load them; CLAHE is used if they are unavailable.

### Dependencies

The notebook installs:

`ultralytics`, `transformers`, `accelerate`, `opencv-python`, `pillow`, `gradio`, and `matplotlib`.

It also uses PyTorch and NumPy. In Colab, these are generally available in the runtime.

## Results and limitations

- The notebook displays recognized text, a plate-format check, and detection/OCR score columns alongside the annotated image.
- The displayed OCR score is a **heuristic based on the length of the cleaned text**; it is not a calibrated probability or TrOCR confidence. Do not interpret it as recognition accuracy.
- The format check is a basic rule-based check, not official validation of registration or ownership.
- The repository does not report a measured accuracy, precision/recall, or latency benchmark. Results depend on lighting, blur, plate size, angle, occlusion, and the input image.
- This is an image-processing demo, not a production or real-time traffic enforcement system.

## Privacy

Vehicle images and plate numbers can be sensitive. Use images you are authorized to process. The Colab notebook runs in a hosted runtime, and the Gradio share link exposes the running interface to anyone with that link while it is active. Avoid uploading sensitive images to a shared demo; remove `share=True` if you do not want to create a public sharing link.

## Demo image source and usage

The following before/after pair demonstrates the notebook output:

| Input image | Annotated output |
| --- | --- |
| ![Input vehicle image](result/input/vehicle.jpg) | ![Vehicle image with detected plates and OCR text](result/output/annotated-result.png) |

The input image is Getty-sourced. Permission to publish the input and annotated output has been confirmed by the project owner. Credit the original image to Getty Images and retain any applicable license or permission details. Educational purpose or attribution alone does not establish fair use; usage rights are specific to the image and jurisdiction.

The images are stored in `result/input/` and `result/output/`. They contain visible registration plates; publish them only under the confirmed permission and avoid using real plate data beyond the demo.

## Repository contents

| File | Description |
| --- | --- |
| [`ANPR_gradio.ipynb`](ANPR_gradio.ipynb) | Complete notebook: model setup, enhancement, detection, OCR, and Gradio UI |
| `assets/pipeline.svg` | Diagram of the image-processing pipeline |
| `result/input/vehicle.jpg` | Demo input image |
| `result/output/annotated-result.png` | Annotated detection and OCR output |

Model weights are fetched at runtime rather than stored in this repository. No dataset or quantitative evaluation results are currently included.

## Potential next steps

- Evaluate on a held-out, labeled dataset and report detection and character-recognition metrics separately.
- Replace the heuristic OCR score with a meaningful confidence method and test plate-format rules against varied valid formats.
- Add a reproducible environment file and a non-notebook entry point if the project is extended beyond Colab.
