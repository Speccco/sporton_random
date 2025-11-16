import os
import uuid
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

# Import the analysis function from your existing script
from analyze_jump import analyze_video_for_jumps

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Jump Counter API",
    description="An API to count the number of jumps in a video file.",
    version="1.0.0"
)

TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

@app.post("/analyze-jumps/", 
          summary="Analyze a video to count jumps",
          response_description="A JSON response containing the total number of jumps detected.")
async def analyze_jumps_endpoint(file: UploadFile = File(...)):
    unique_id = str(uuid.uuid4())
    video_path = os.path.join(TEMP_DIR, f"{unique_id}_{file.filename}")
    output_path = os.path.join(TEMP_DIR, f"analyzed_{unique_id}_{file.filename}")

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"Processing video: {video_path}")
        jump_count = analyze_video_for_jumps(video_path, output_path)
        print(f"Analysis complete. Jumps detected: {jump_count}")

        return JSONResponse(
            status_code=200,
            content={
                "filename": file.filename,
                "jump_count": jump_count,
                "message": "Analysis successful"
            }
        )

    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"An error occurred during video processing: {str(e)}"
        )

    finally:
        if os.path.exists(video_path):
            os.remove(video_path)
        if os.path.exists(output_path):
            os.remove(output_path)
        print("Temporary files cleaned up.")

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Welcome to the Jump Counter API. Use the /docs endpoint to see the API documentation."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5002)
