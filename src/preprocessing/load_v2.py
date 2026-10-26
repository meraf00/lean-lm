import os
import ijson
import json
from dotenv import load_dotenv

load_dotenv()

DATASET_DIR = os.getenv("DATASET_DIR")


# dataset_path = os.path.join(DATASET_DIR, "dump.json")
# with open(dataset_path, "r", encoding="utf-8") as f:
#     for channel in ijson.items(f, "chats.list.item"):
#         print(channel["name"])
#         output_path = os.path.join(DATASET_DIR, "output", f"{channel['id']}.json")
#         with open(output_path, "w", encoding="utf-8") as out:
#             pretty_json = json.dumps(channel, indent=4, default=str, ensure_ascii=False)
#             out.write(pretty_json)


docs = ["9696715818.json", "9720515141.json"]
for doc in docs:
    dataset_path = os.path.join(DATASET_DIR, "amharic_content", doc)
    with open(dataset_path, "r", encoding="utf-8") as f:
        for messages in ijson.items(f, "messages.item"):
            # print(messages, type(messages), "text_entities" in messages)
            # input()
            if "text_entities" in messages:
                for text_entity in messages["text_entities"]:
                    if text_entity["type"] == "plain":
                        print(text_entity["text"].replace("\n", " ").strip())
                        # input()
                    # input()
            # for message in messages:
            #     pretty_json = json.dumps(message, indent=4)
            #     print(pretty_json)
            #     input()
