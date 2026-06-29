import uvicorn

if __name__ == "__main__":
    print("Iniciando microservicio de Machine Learning SUMS...")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
