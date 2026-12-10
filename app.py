"""Entry point: `python app.py` (or `uvicorn qna.api:app`)."""
import uvicorn

from qna.config import config

if __name__ == "__main__":
    uvicorn.run("qna.api:app", host="127.0.0.1", port=config.PORT, reload=False)
