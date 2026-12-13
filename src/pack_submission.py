"""Package final submission zip matching the exact required directory structure."""

import argparse
import zipfile
from pathlib import Path


def add_path_to_zip(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> int:
    count = 0
    if src.is_file():
        zf.write(src, arcname=arc_prefix)
        return 1
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(src).as_posix()
            zf.write(p, arcname=f"{arc_prefix}/{rel}")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Package final coursework zip")
    parser.add_argument("--class-name", default="25大数据(本)", help="Student class name prefix")
    parser.add_argument("--project-name", default="智能花卉品种识别与养护助手", help="Project name")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    folder_name = f"{args.class_name}_{args.project_name}"
    zip_path = project_root / f"{folder_name}.zip"

    include_items = [
        (project_root / "README.md", f"{folder_name}/README.md"),
        (project_root / "requirements.txt", f"{folder_name}/requirements.txt"),
        (project_root / "requirements.docker.txt", f"{folder_name}/requirements.docker.txt"),
        (project_root / "Dockerfile", f"{folder_name}/Dockerfile"),
        (project_root / ".dockerignore", f"{folder_name}/.dockerignore"),
        (project_root / "docker-compose.yml", f"{folder_name}/docker-compose.yml"),
        (project_root / "source_repository.txt", f"{folder_name}/source_repository.txt"),
        (project_root / "src", f"{folder_name}/src"),
        (project_root / "frontend", f"{folder_name}/frontend"),
        (project_root / "dataset" / "dataset_manifest.csv", f"{folder_name}/dataset/dataset_manifest.csv"),
        (project_root / "dataset" / "samples", f"{folder_name}/dataset/samples"),
        (project_root / "dataset" / "demo_test", f"{folder_name}/dataset/demo_test"),
        (project_root / "runs", f"{folder_name}/runs"),
        (project_root / "models" / "best_model.pth", f"{folder_name}/models/best_model.pth"),
        (project_root / "models" / "model_config.json", f"{folder_name}/models/model_config.json"),
        (project_root / "models" / "data_summary.json", f"{folder_name}/models/data_summary.json"),
        (project_root / "models" / "experiments_summary.json", f"{folder_name}/models/experiments_summary.json"),
        (project_root / "models" / "eval_results.json", f"{folder_name}/models/eval_results.json"),
        (project_root / "models" / "system_test_results.json", f"{folder_name}/models/system_test_results.json"),
        (project_root / "report" / "项目设计报告.docx", f"{folder_name}/report/项目设计报告.docx"),
        (project_root / "video", f"{folder_name}/video"),
    ]

    total_files = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in include_items:
            if not src.exists():
                raise FileNotFoundError(f"Required submission item missing: {src}")
            total_files += add_path_to_zip(zf, src, arc)

    print(f"Submission package created: {zip_path}")
    print(f"Total files packed: {total_files}, Zip size: {zip_path.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
