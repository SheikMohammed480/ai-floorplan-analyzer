import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib import request, error

BASE_DIR = Path(__file__).resolve().parent.parent
LS_EXE = Path(os.environ.get("LABEL_STUDIO_EXE") or shutil.which("label-studio") or "label-studio")  # set LABEL_STUDIO_EXE to a full path if needed
LS_CONFIG = BASE_DIR / "label_studio_project" / "label_config.xml"
LS_TASKS = BASE_DIR / "label_studio_project" / "tasks_with_annotations.json"


def start_label_studio(port: int = 8080):
    if not LS_EXE.exists():
        raise FileNotFoundError(f"Label Studio executable not found at {LS_EXE}")
    env = os.environ.copy()
    env["LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED"] = "true"
    env["LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"] = str(BASE_DIR)
    print(f"Starting Label Studio on http://localhost:{port} with local file root {BASE_DIR}...")
    subprocess.Popen([str(LS_EXE), "start", "--port", str(port)], env=env)


def api_call(url: str, token: str, method: str = "GET", payload=None):
    headers = {"Authorization": f"Token {token}", "Content-Type": "application/json"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = request.Request(url, data=data, headers=headers, method=method)
    with request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def create_project_and_import(url: str, token: str, title: str = "AI Floorplan Analyzer"):
    label_config = LS_CONFIG.read_text(encoding="utf-8")
    projects = api_call(f"{url.rstrip('/')}/api/projects/", token)
    existing = [p for p in projects.get("results", []) if p.get("title") == title]

    if existing:
        project = existing[0]
        print(f"Using existing Label Studio project ID={project['id']} ('{title}')")
    else:
        project = api_call(
            f"{url.rstrip('/')}/api/projects/",
            token,
            method="POST",
            payload={
                "title": title,
                "description": "Wall, Door, Window, and Architectural Fixture annotation project for YOLO & YOLO-Seg.",
                "label_config": label_config,
            },
        )
        print(f"Created Label Studio project ID={project['id']} ('{title}')")

    if LS_TASKS.exists():
        tasks = json.loads(LS_TASKS.read_text(encoding="utf-8"))
        res = api_call(
            f"{url.rstrip('/')}/api/projects/{project['id']}/import",
            token,
            method="POST",
            payload=tasks,
        )
        print(f"Imported {len(tasks)} pre-annotated floorplan tasks: {res}")
    return project


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Setup and sync local Label Studio project.")
    parser.add_argument("--start", action="store_true", help="Launch local Label Studio server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--token", default=os.environ.get("LABEL_STUDIO_API_KEY", ""))
    args = parser.parse_args()

    if args.start:
        start_label_studio(args.port)
    elif args.token:
        create_project_and_import(args.url, args.token)
    else:
        print("Label Studio config ready at:", LS_CONFIG)
        print("Pre-annotated tasks ready at:", LS_TASKS)
        print("Run with --start to launch Label Studio, or --token <API_TOKEN> to create & import the project via API.")
