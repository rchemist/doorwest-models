# doorwest-models

Optional on-device model files for the DoorWest mobile app. The app downloads a file from this repository's Releases only when the user turns the feature on, verifies its SHA-256, and keeps it on the device. Nothing is uploaded.

도어웨스트 앱이 사용자가 기능을 켤 때만 받아 가는 선택형 모델 파일입니다. 앱은 받은 파일의 SHA-256을 확인하고 기기에만 둡니다. 기기에서 어떤 데이터도 올리지 않습니다.

## uvdoc (휜 종이 펴기, 정밀)

| | |
|---|---|
| Source | UVDoc: Neural Grid-based Document Unwarping — https://github.com/tanguymagne/UVDoc |
| Source commit | `4c9b82b537057aff2526e6dd118a847cdd072e82` |
| Weights | `model/best_model.pkl`, SHA-256 `7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23` |
| License | MIT, Copyright (c) 2023 Tanguy MAGNE — see `uvdoc/LICENSE` |
| Training data | Doc3D (https://github.com/cvlab-stonybrook/doc3D-dataset), MIT |
| Conversion | `uvdoc/export_onnx.py` (ONNX opset 17, 2D grid head only, fp32) |
| File | `uvdoc_grid.onnx` in Release `uvdoc-v1` |
| File SHA-256 | see the Release notes |

Input `image` 1×3×712×488 (RGB, 0–1). Output `grid` 1×2×45×31 (normalized backward map, align_corners=True).
