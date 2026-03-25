from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Convert an Ultralytics .pt model to .onnx"
	)
	parser.add_argument(
		"--input",
		default="best.pt",
		help="Path to source .pt model (default: best.pt)",
	)
	parser.add_argument(
		"--output",
		default="best.onnx",
		help="Path to destination .onnx file (default: best.onnx)",
	)
	parser.add_argument(
		"--imgsz",
		type=int,
		default=640,
		help="Inference image size for export (default: 640)",
	)
	parser.add_argument(
		"--opset",
		type=int,
		default=12,
		help="ONNX opset version (default: 12)",
	)
	parser.add_argument(
		"--dynamic",
		action="store_true",
		help="Enable dynamic input shape in ONNX",
	)
	parser.add_argument(
		"--half",
		action="store_true",
		help="Export model with FP16 precision (if supported)",
	)
	parser.add_argument(
		"--no-simplify",
		action="store_true",
		help="Disable ONNX graph simplification",
	)
	return parser.parse_args()


def resolve_export_path(export_result: object) -> Path:
	if isinstance(export_result, (str, Path)):
		return Path(export_result)
	if isinstance(export_result, list) and export_result:
		return Path(export_result[0])
	raise RuntimeError("Could not determine exported ONNX file path.")


def main() -> None:
	args = parse_args()

	input_path = Path(args.input).expanduser().resolve()
	if not input_path.exists():
		raise FileNotFoundError(f"Model file not found: {input_path}")
	if input_path.suffix.lower() != ".pt":
		raise ValueError("Input model must be a .pt file")

	output_path = Path(args.output).expanduser().resolve()
	output_path.parent.mkdir(parents=True, exist_ok=True)

	model = YOLO(str(input_path))
	export_result = model.export(
		format="onnx",
		imgsz=args.imgsz,
		opset=args.opset,
		dynamic=args.dynamic,
		half=args.half,
		simplify=not args.no_simplify,
	)
	exported_onnx = resolve_export_path(export_result)

	if exported_onnx.resolve() != output_path:
		shutil.copy2(exported_onnx, output_path)

	print(f"Export completed: {output_path}")


if __name__ == "__main__":
	main()
