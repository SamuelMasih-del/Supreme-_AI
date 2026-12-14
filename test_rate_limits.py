import os
import shutil
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

BASE = Path.home() / "supreme-ai"
SOURCE = BASE / "supreme_ai_migration_test.db"
TEST_DB = BASE / "supreme_ai_rate_test.db"

if not SOURCE.exists():
    raise SystemExit("Migration test database not found.")

if TEST_DB.exists():
    raise SystemExit(
        "Rate test DB already exists. Do not overwrite it."
    )

shutil.copy2(SOURCE, TEST_DB)
os.environ["SUPREME_DATABASE_PATH"] = str(TEST_DB)

import main

def reset_limiter():
    main.limiter.reset()

with TestClient(
    main.app,
    raise_server_exceptions=False
) as client:

    suffix = uuid.uuid4().hex[:12]

    # Registration: 3 allowed, 4th limited
    reset_limiter()
    register_results = []

    for i in range(4):
        response = client.post(
            "/api/auth/register",
            json={
                "email": f"rate-{i}-{suffix}@example.com",
                "password": "TestPassword2026!"
            }
        )
        register_results.append(response.status_code)

    print("Registration:", register_results)

    assert register_results[:3] == [200, 200, 200]
    assert register_results[3] == 429
    print("PASS: Registration limit is 3/hour")

    # Login: create one account first
    reset_limiter()

    email = f"login-{suffix}@example.com"
    password = "TestPassword2026!"

    created = client.post(
        "/api/auth/register",
        json={"email": email, "password": password}
    )
    assert created.status_code == 200, created.text

    reset_limiter()
    login_results = []

    for _ in range(6):
        response = client.post(
            "/api/auth/login",
            json={"email": email, "password": password}
        )
        login_results.append(response.status_code)

    print("Login:", login_results)

    assert login_results[:5] == [200, 200, 200, 200, 200]
    assert login_results[5] == 429
    print("PASS: Login limit is 5/minute")

print("\nALL RATE-LIMIT TESTS PASSED")
print("Test database:", TEST_DB)
