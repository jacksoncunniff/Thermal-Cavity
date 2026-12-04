from pathlib import Path

def save_data(fileName: str):
    
    project_dir = str(Path(__file__).parent.parent.parent)
    savePath = project_dir + "/results/" + fileName

    print(savePath)

    pass