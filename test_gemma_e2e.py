
import os
import tempfile
import traceback
import uuid
from pathlib import Path

from fastapi.testclient import TestClient


# --------------------------------------------------
# ISOLATED TEMPORARY DATABASE
# Must be configured before importing backend modules.
# --------------------------------------------------

TEMP_DIR = tempfile.TemporaryDirectory()

os.environ["SUPREME_DATABASE_PATH"] = str(
    Path(TEMP_DIR.name) / "gemma_e2e_test.db"
)

import database
import main


def run_gemma_e2e_test():

    engine = None
    client = None

    try:
        print("\n========================================")
        print(" SUPREME AI - REAL GEMMA E2E TEST")
        print("========================================\n")

        # 1. Initialize isolated database.
        print("[1/7] Initializing isolated database...")

        database.initialize_database()

        print("PASS: Temporary database initialized.")

        # 2. Load actual Gemma model.
        print("\n[2/7] Loading real Gemma model...")
        print("This may take some time on your device.")

        engine = main.open_model()

        if engine is None:
            raise RuntimeError("Gemma model failed to load.")

        main.app.state.engine = engine

        print("PASS: Gemma model loaded successfully.")

        # 3. Create a real test account.
        print("\n[3/7] Creating test account...")

        email = f"gemma-{uuid.uuid4().hex[:10]}@test.local"
        password = "GemmaE2ETest123!"

        password_hash, salt, iterations = (
            main.hash_password(password)
        )

        user = database.create_user(
            email,
            password_hash,
            salt,
            iterations
        )

        user_id = user["user_id"]

        print("PASS: Test account created.")

        # 4. Generate authenticated access token.
        print("\n[4/7] Creating authenticated session...")

        token, _ = main.create_access_token(user_id)

        headers = {
            "Authorization": f"Bearer {token}"
        }

        print("PASS: Authentication token created.")

        # 5. Send actual chat request through FastAPI.
        print("\n[5/7] Sending real message to Gemma...")

        client = TestClient(main.app)

        prompt = (
            "Reply in simple English. "
            "Introduce yourself as SUPREME AI "
            "in two short sentences."
        )

        response = client.post(
            "/api/chat",
            headers=headers,
            json={"message": prompt}
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Chat API failed: {response.status_code} "
                f"- {response.text}"
            )

        data = response.json()

        answer = data.get("response", "")
        session_id = data.get("session_id")

        if not answer.strip():
            raise RuntimeError(
                "Gemma returned an empty response."
            )

        if not session_id:
            raise RuntimeError(
                "Chat API did not return a session ID."
            )

        print("PASS: Real Gemma generated a response.")
        print("\n----- GEMMA RESPONSE -----")
        print(answer)
        print("--------------------------")

        # 6. Verify persisted database messages.
        print("\n[6/7] Verifying database persistence...")

        history = client.get(
            f"/api/chat/{session_id}",
            headers=headers
        )

        if history.status_code != 200:
            raise RuntimeError(
                f"History API failed: {history.status_code}"
            )

        messages = history.json().get("messages", [])

        if len(messages) != 2:
            raise RuntimeError(
                f"Expected 2 messages, got {len(messages)}"
            )

        if messages[0]["role"] != "user":
            raise RuntimeError(
                "First stored message is not from user."
            )

        if messages[0]["content"] != prompt:
            raise RuntimeError(
                "Stored user message does not match prompt."
            )

        if messages[1]["role"] != "assistant":
            raise RuntimeError(
                "Second stored message is not from assistant."
            )

        if messages[1]["content"] != answer:
            raise RuntimeError(
                "Stored assistant response does not match."
            )

        print("PASS: User message persisted.")
        print("PASS: Assistant response persisted.")
        print("PASS: Chat history verified.")

        # 7. Verify health endpoint.
        print("\n[7/7] Checking backend health...")

        health = client.get("/api/health")

        if health.status_code != 200:
            raise RuntimeError("Health endpoint failed.")

        health_data = health.json()

        if health_data.get("model_connected") is not True:
            raise RuntimeError(
                "Health endpoint reports model disconnected."
            )

        print("PASS: Backend and model are connected.")

        print("\n========================================")
        print(" REAL GEMMA E2E TEST SUCCESS")
        print("========================================")
        print("Database: Temporary isolated database")
        print("Model: Real Gemma inference")
        print("Authentication: Verified")
        print("Chat response: Verified")
        print("Persistence: Verified")
        print("Health: Verified")
        print("\nALL CHECKS PASSED.")

        return True

    except Exception as exc:

        print("\n========================================")
        print(" REAL GEMMA E2E TEST FAILED")
        print("========================================")
        print(f"Error: {exc}")
        traceback.print_exc()

        return False

    finally:

        if client is not None:
            client.close()

        main.app.state.engine = None

        if engine is not None:
            try:
                print("\nClosing Gemma engine...")
                main.close_model(engine)
                print("Gemma engine closed.")
            except Exception as exc:
                print(f"Model cleanup warning: {exc}")

        TEMP_DIR.cleanup()


if __name__ == "__main__":

    success = run_gemma_e2e_test()

    if not success:
        raise SystemExit(1)
