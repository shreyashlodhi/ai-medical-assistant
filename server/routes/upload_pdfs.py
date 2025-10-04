from fastapi import APIRouter, UploadFile, File
from typing import List
from modules.load_vectorestore import load_vectore
from fastapi.responses import JSONResponse
from logger import logger

router=APIRouter()

@router.post("/upload_pdfs/")
async def upload_pdfs(files:List[UploadFile] = File(...)):
    try:
        logger.info("Recieved uploaded files")
        load_vectore(files)
        logger.info("Document added to vectorstore")
        return {"messages":"Files processed and vectorestore updated"}
    except Exception as e:
        logger.exception("Error during PDF upload")
        return JSONResponse(status_code=500,content={"error":str(e)})