from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
import os

# SQLite database file path (stored locally in the microservice directory)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./sums_inference_history.db")

# Create engine. SQLite needs connect_args={"check_same_thread": False} for multi-threading in FastAPI
engine = create_engine(
    DATABASE_URL, connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Dependency to get db session per request
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
