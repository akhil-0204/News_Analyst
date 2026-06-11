from app.config import get_settings
from app.database import SessionLocal, init_db
from app.services import seed_from_yaml


def main() -> None:
    init_db()
    with SessionLocal() as session:
        seed_from_yaml(session, get_settings())
    print("Seeded sources and sectors.")


if __name__ == "__main__":
    main()
