import os
import ijson
from dotenv import load_dotenv

load_dotenv()

DATASET_DIR = os.getenv("DATASET_DIR")


dataset_path = os.path.join(DATASET_DIR, "dump.json")
with open(dataset_path, "r", encoding="utf-8") as f:
    for prefix, event, value in ijson.parse(f):
        print({"prefix": prefix, "event": event, "value": value})
        input()
