import json
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "GloriaGeng/REALM-Bench"
REMOTE_FILENAME = "JSSP/J2.json"
LOCAL_COPY = Path("data/J2.json")


def load_j2_dataset(force_download: bool = False) -> dict:
    LOCAL_COPY.parent.mkdir(parents=True, exist_ok=True)

    if LOCAL_COPY.exists() and not force_download:
        with LOCAL_COPY.open("r", encoding="utf-8") as f:
            return json.load(f)

    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=REMOTE_FILENAME,
        repo_type="dataset",
    )
    with open(downloaded_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with LOCAL_COPY.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return data


if __name__ == "__main__":
    dataset = load_j2_dataset()
    instances = dataset.get("instances", [])
    print(f"Loaded {len(instances)} instances from J2.json")
    if instances:
        first = instances[0]
        print("First instance keys:", list(first.keys()))
        print("Jobs count:", len(first.get("jobs", [])))
        print("Disruptions count:", len(first.get("disruptions", [])))