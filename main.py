"""
Project entrypoint. Re-exports the FastAPI app built by
app.api.main.create_app() so both of these work:

    uvicorn main:app --reload
    uvicorn app.api.main:create_app --factory --reload
"""

from app.api.main import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)