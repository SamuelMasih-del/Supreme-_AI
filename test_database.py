
import os
import tempfile
import unittest
from pathlib import Path

# Set temporary database BEFORE importing database.py
TEMP_DIR = tempfile.TemporaryDirectory()
os.environ["SUPREME_DATABASE_PATH"] = str(
    Path(TEMP_DIR.name) / "test_supreme_ai.db"
)

import database


class DatabaseTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        database.initialize_database()

    def setUp(self):
        self.email = f"user_{id(self)}@test.local"
        self.user = database.create_user(
            self.email,
            b"test_password_hash",
            b"test_salt",
            310000
        )
        self.user_id = self.user["user_id"]

    def test_user_creation_and_lookup(self):
        self.assertEqual(
            database.get_user_by_email(self.email)["user_id"],
            self.user_id
        )
        self.assertEqual(
            database.get_user_by_id(self.user_id)["email"],
            self.email
        )

    def test_auth_session_expiry_and_revocation(self):
        token_hash = "test_token_hash"
        expiry = 2000000000

        database.create_auth_session(
            token_hash, self.user_id, expiry
        )

        self.assertIsNotNone(
            database.get_auth_session(token_hash, 1000000000)
        )

        self.assertIsNone(
            database.get_auth_session(token_hash, expiry)
        )

        self.assertTrue(
            database.revoke_auth_session(token_hash)
        )

        self.assertIsNone(
            database.get_auth_session(token_hash, 1000000000)
        )

    def test_chat_ownership(self):
        session_id = database.create_session(
            self.user_id, "Test Chat"
        )

        self.assertIsNotNone(
            database.get_session(session_id, self.user_id)
        )

        self.assertIsNone(
            database.get_session(session_id, "wrong_user")
        )

        self.assertEqual(
            len(database.list_sessions(self.user_id)), 1
        )

    def test_message_save_and_history(self):
        session_id = database.create_session(self.user_id)

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Welcome"}
        ]

        database.save_messages(
            session_id, self.user_id, messages
        )

        history = database.get_chat_history(
            session_id, self.user_id
        )

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "Hello")
        self.assertEqual(history[1]["content"], "Welcome")

    def test_invalid_role_rolls_back_all_messages(self):
        session_id = database.create_session(self.user_id)

        with self.assertRaises(ValueError):
            database.save_messages(
                session_id,
                self.user_id,
                [
                    {"role": "user", "content": "Valid"},
                    {"role": "system", "content": "Invalid"}
                ]
            )

        self.assertEqual(
            database.get_chat_history(
                session_id, self.user_id
            ),
            []
        )

    def test_delete_session_and_cascade(self):
        session_id = database.create_session(self.user_id)

        database.save_messages(
            session_id,
            self.user_id,
            [{"role": "user", "content": "Delete me"}]
        )

        self.assertTrue(
            database.delete_chat_history(
                session_id, self.user_id
            )
        )

        self.assertIsNone(
            database.get_session(session_id, self.user_id)
        )

        self.assertEqual(
            database.get_chat_history(
                session_id, self.user_id
            ),
            []
        )

    def test_foreign_key_protection(self):
        with self.assertRaises(Exception):
            database.create_session("nonexistent_user")

    def test_database_counts(self):
        session_id = database.create_session(self.user_id)

        database.save_messages(
            session_id,
            self.user_id,
            [{"role": "user", "content": "Count test"}]
        )

        self.assertEqual(
            database.get_user_session_count(self.user_id), 1
        )
        self.assertGreaterEqual(database.get_session_count(), 1)
        self.assertGreaterEqual(database.get_message_count(), 1)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        TEMP_DIR.cleanup()
