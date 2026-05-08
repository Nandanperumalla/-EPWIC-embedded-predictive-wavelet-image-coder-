from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
from main import run_compression

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    file_location = f"uploads/{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)
    
    try:
        metrics = run_compression(image_path=file_location)
        
        # Make metrics JSON serializable
        safe_metrics = {
            "original_size_bits": int(metrics["original_size_bits"]),
            "raw_bitplane_bits": int(metrics["raw_bitplane_bits"]),
            "entropy_estimated_bits": float(metrics["entropy_estimated_bits"]),
            "compression_ratio": float(metrics["compression_ratio"]),
            "reconstructions": []
        }
        
        for r in metrics["reconstructions"]:
            safe_metrics["reconstructions"].append({
                "stage_name": r["stage_name"],
                "mse": float(r["mse"]),
                "psnr": float(r["psnr"]),
                "filename": r["filename"]
            })
            
        return {"status": "success", "metrics": safe_metrics}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/outputs/{filename}")
def get_output_file(filename: str):
    file_path = os.path.join("outputs", filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    return {"status": "error", "message": "File not found"}
