
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient


# --------------------------------------------------
# ISOLATED TEST DATABASE
# Set database path BEFORE importing backend modules.
# --------------------------------------------------

TEMP_DIR = tempfile.TemporaryDirectory()

os.environ["SUPREME_DATABASE_PATH"] = str(
    Path(TEMP_DIR.name) / "test_supreme_ai.db"
)

import database
import main


class FastAPIIntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        database.initialize_database()

        # Create reusable test account.
        password = "StrongTestPass123!"
        password_hash, salt, iterations = main.hash_password(password)

        cls.user = database.create_user(
            "integration@test.local",
            password_hash,
            salt,
            iterations
        )

        cls.user_id = cls.user["user_id"]
        cls.password = password

        # Placeholder engine: no real Gemma model is loaded.
        main.app.state.engine = object()

        # Avoid starting the real application lifespan.
        cls.client = TestClient(main.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def token_for(self, user_id=None):
        user_id = user_id or self.user_id
        token, _ = main.create_access_token(user_id)
        return token

    def headers_for(self, user_id=None):
        return {
            "Authorization": f"Bearer {self.token_for(user_id)}"
        }

    # --------------------------------------------------
    # HEALTH
    # --------------------------------------------------

    def test_health_endpoint(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    # --------------------------------------------------
    # REGISTRATION
    # --------------------------------------------------

    def test_registration_and_duplicate_email(self):
        payload = {
            "email": "new-integration@test.local",
            "password": "AnotherStrongPass123!"
        }

        first = self.client.post(
            "/api/auth/register",
            json=payload
        )

        self.assertEqual(first.status_code, 200)
        self.assertIn("access_token", first.json())

        duplicate = self.client.post(
            "/api/auth/register",
            json=payload
        )

        self.assertEqual(duplicate.status_code, 409)

    # --------------------------------------------------
    # LOGIN
    # --------------------------------------------------

    def test_login_and_invalid_password(self):
        good = self.client.post(
            "/api/auth/login",
            json={
                "email": "integration@test.local",
                "password": self.password
            }
        )

        self.assertEqual(good.status_code, 200)
        self.assertIn("access_token", good.json())

        bad = self.client.post(
            "/api/auth/login",
            json={
                "email": "integration@test.local",
                "password": "WrongPassword123!"
            }
        )

        self.assertEqual(bad.status_code, 401)

    # --------------------------------------------------
    # AUTHENTICATION
    # --------------------------------------------------

    def test_authentication_required(self):
        response = self.client.get("/api/auth/me")

        self.assertEqual(response.status_code, 401)

    def test_current_user(self):
        response = self.client.get(
            "/api/auth/me",
            headers=self.headers_for()
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["user"]["user_id"],
            self.user_id
        )

    # --------------------------------------------------
    # CHAT SESSIONS
    # --------------------------------------------------

    def test_session_create_and_list(self):
        headers = self.headers_for()

        created = self.client.post(
            "/api/sessions",
            headers=headers
        )

        self.assertEqual(created.status_code, 200)

        session_id = created.json()["session_id"]

        listed = self.client.get(
            "/api/sessions",
            headers=headers
        )

        self.assertEqual(listed.status_code, 200)

        ids = [
            item["session_id"]
            for item in listed.json()["sessions"]
        ]

        self.assertIn(session_id, ids)

    # --------------------------------------------------
    # CHAT WITH MOCKED MODEL
    # --------------------------------------------------

    def test_chat_with_mocked_model(self):
        headers = self.headers_for()

        async def mocked_generate(
            engine,
            session_id,
            user_id,
            message
        ):
            # Simulate the database persistence performed
            # by the real generate_sync() function.
            database.save_messages(
                session_id,
                user_id,
                [
                    {
                        "role": "user",
                        "content": message
                    },
                    {
                        "role": "assistant",
                        "content": "Mocked SUPREME AI response"
                    }
                ]
            )

            return "Mocked SUPREME AI response"

        with patch.object(
            main,
            "generate_with_model",
            new=AsyncMock(side_effect=mocked_generate)
        ):
            response = self.client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Hello SUPREME AI"}
            )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["assistant"], "SUPREME AI")
        self.assertEqual(
            data["response"],
            "Mocked SUPREME AI response"
        )

        session_id = data["session_id"]

        history = self.client.get(
            f"/api/chat/{session_id}",
            headers=headers
        )

        self.assertEqual(history.status_code, 200)
        self.assertEqual(
            len(history.json()["messages"]),
            2
        )

    # --------------------------------------------------
    # USER OWNERSHIP ISOLATION
    # --------------------------------------------------

    def test_user_ownership_isolation(self):
        other_hash, other_salt, other_iterations = (
            main.hash_password("OtherStrongPass123!")
        )

        other_user = database.create_user(
            "other-integration@test.local",
            other_hash,
            other_salt,
            other_iterations
        )

        session_id = database.create_session(
            self.user_id,
            "Private Chat"
        )

        other_headers = self.headers_for(
            other_user["user_id"]
        )

        response = self.client.get(
            f"/api/chat/{session_id}",
            headers=other_headers
        )

        self.assertEqual(response.status_code, 404)

        delete_response = self.client.delete(
            f"/api/chat/{session_id}",
            headers=other_headers
        )

        self.assertEqual(delete_response.status_code, 404)

        # Original owner must retain access.
        self.assertIsNotNone(
            database.get_session(session_id, self.user_id)
        )

    # --------------------------------------------------
    # LOGOUT
    # --------------------------------------------------

    def test_logout_revokes_token(self):
        token = self.token_for()

        headers = {
            "Authorization": f"Bearer {token}"
        }

        logout = self.client.post(
            "/api/auth/logout",
            headers=headers
        )

        self.assertEqual(logout.status_code, 200)
        self.assertTrue(logout.json()["logged_out"])

        after_logout = self.client.get(
            "/api/auth/me",
            headers=headers
        )

        self.assertEqual(after_logout.status_code, 401)

    # --------------------------------------------------
    # MODEL UNAVAILABLE
    # --------------------------------------------------

    def test_model_unavailable(self):
        previous_engine = main.app.state.engine
        main.app.state.engine = None

        try:
            response = self.client.post(
                "/api/chat",
                headers=self.headers_for(),
                json={"message": "Hello"}
            )

            self.assertEqual(response.status_code, 503)

        finally:
            main.app.state.engine = previous_engine

    # --------------------------------------------------
    # CHAT DELETE
    # --------------------------------------------------

    def test_chat_session_delete(self):
        headers = self.headers_for()

        created = self.client.post(
            "/api/sessions",
            headers=headers
        )

        self.assertEqual(created.status_code, 200)

        session_id = created.json()["session_id"]

        deleted = self.client.delete(
            f"/api/chat/{session_id}",
            headers=headers
        )

        self.assertEqual(deleted.status_code, 200)
        self.assertTrue(deleted.json()["deleted"])

        missing = self.client.get(
            f"/api/chat/{session_id}",
            headers=headers
        )

        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        TEMP_DIR.cleanup()
