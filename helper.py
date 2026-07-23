import json
import pandas as pd
import os
from huggingface_hub import login, create_repo, upload_folder

def create_jsonl_VLM(start:int,end:int,filename:str,TargetName:str,MedicineCloumn:int,ImageColumn:int,PrescriptionImage:str):
    """
    This function converts the data set into .jsonl format so that it can be fed into VLM.
    """
    df = pd.read_csv(TargetName)
    x = df.iloc[:,MedicineCloumn].values
    image_name = df.iloc[:,ImageColumn].values

    os.makedirs("jsonl", exist_ok=True)

    with open(os.path.join('jsonl',filename), "w", encoding="utf-8") as f:
        for i in range(start,end):
            answer = {"medicine_name": x[i]}
            line ={"messages": [{"role": "user","content": [{"type": "image","image":os.path.join(PrescriptionImage, str(image_name[i])).replace("\\", "/")},{"type": "text","text": "Extract medicine information."}]},{"role": "assistant","content": [{"type": "text","text": json.dumps(answer, ensure_ascii=False)}]}]}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")



def push_to_hub(username:str,dataset_name: str, repo_type: str, folder_path: str, path_in_repo: str = ""):

    repo_id = f"{username}/{dataset_name}"

    try:
        create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            exist_ok=True
        )

        upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=folder_path,
            path_in_repo=path_in_repo
        )

        print(f"Dataset uploaded successfully to {repo_id}.")
        return repo_id

    except Exception as e:
        print(f"Upload failed: {e}")
        raise
