# SPDX-License-Identifier: GPL-3.0-only
"""Offline checks for Orbit. No model, browser, API account or network required."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PySide6.QtCore import QObject, Signal

import orbit_project as orbit


ENDPOINT = "http://127.0.0.1:11434"
MODEL = {"name": "example:4b", "digest": "local-digest", "thinking_supported": True}
SOLUTION = {"previous": "back", "next": "forward", "save": "flip"}


class FakeClient(QObject):
    event = Signal(object)
    failed = Signal(str)

    def __init__(self, parent, endpoint):
        super().__init__(parent)
        self.endpoint = endpoint
        self.calls = []
        self.closed = False
        self.serial = 0

    def generate(self, model, messages, **options):
        self.serial += 1
        self.calls.append((model, messages, options, self.json_schema))
        return True

    def respond(self, reply, *, serial=None, limit=False, cancelled=False):
        self.event.emit({"type": "done", "id": self.serial if serial is None else serial,
                         "text": json.dumps(reply), "cancelled": cancelled,
                         "metrics": {"total_seconds": 0.1, "input_tokens": 10, "output_tokens": 5,
                                     "hit_token_limit": limit}})

    def close(self):
        self.closed = True


class RouteTests(unittest.TestCase):
    def setUp(self):
        local = SimpleNamespace(endpoint=ENDPOINT)
        self.page = SimpleNamespace(ollama_client=local, client=local, uses_local_inference=lambda: True,
                                    tag=MODEL.copy())
        self.catalog = MODEL.copy()
        self.window = SimpleNamespace(endpoint=ENDPOINT, chat_page=self.page,
                                      delegation_catalog=lambda: iter([self.catalog]))

    def test_requires_a_matching_verified_local_model(self):
        self.assertEqual(orbit.local_route(self.window), MODEL)
        for field, value in [("digest", "changed"), ("digest", ""), ("name", "other"),
                             ("backend", "api"), ("_unverified", True),
                             ("remote_host", "example.test"), ("remote_model", "other")]:
            with self.subTest(field=field), patch.dict(self.catalog, {field: value}):
                self.assertIsNone(orbit.local_route(self.window))

    def test_no_network_provider_fallback(self):
        self.page.client = object()
        self.assertIsNone(orbit.local_route(self.window))
        self.page.client = self.page.ollama_client
        self.window.endpoint = "http://localhost:2222"
        self.assertIsNone(orbit.local_route(self.window))
        self.window.endpoint = self.page.ollama_client.endpoint = "https://example.test"
        self.assertIsNone(orbit.local_route(self.window))

    def test_fails_closed_for_cloud_and_empty_selections(self):
        for name in ("example:cloud", "EXAMPLE-CLOUD", ""):
            self.page.tag["name"] = self.catalog["name"] = name
            self.assertIsNone(orbit.local_route(self.window))
        self.page.tag = {}
        self.assertIsNone(orbit.local_route(self.window))
        self.page.tag = MODEL.copy()
        self.page.uses_local_inference = lambda: False
        self.assertIsNone(orbit.local_route(self.window))


class RepairTests(unittest.TestCase):
    def setUp(self):
        client = patch.object(orbit, "OllamaChatClient", FakeClient)
        client.start()
        self.addCleanup(client.stop)
        self.run_model = orbit.RepairRun()
        self.addCleanup(self.run_model.cancel)
        self.results, self.errors, self.roles = [], [], []
        self.run_model.finished.connect(self.results.append)
        self.run_model.failed.connect(self.errors.append)
        self.run_model.progress.connect(self.roles.append)

    def launch(self, n):
        self.assertTrue(self.run_model.start(ENDPOINT, MODEL, n))
        return self.run_model.client

    def test_no_cloud_route_or_unsupported_team_size_even_on_direct_start(self):
        for endpoint, model, n in [("https://example.test", MODEL, 1), (ENDPOINT, MODEL, 2),
                                   (ENDPOINT, dict(MODEL, backend="api"), 4),
                                   (ENDPOINT, dict(MODEL, name="sample:cloud"), 1),
                                   (ENDPOINT, dict(MODEL, remote_model="cloud"), 4)]:
            self.assertFalse(self.run_model.start(endpoint, model, n))
            self.assertIsNone(self.run_model.client)
        self.assertFalse(self.roles)

    def test_solo_is_one_bounded_request_without_chat_or_tools(self):
        client = self.launch(1)
        self.assertFalse(self.run_model.start(ENDPOINT, MODEL, 4))
        model, messages, options, schema = client.calls[0]
        self.assertEqual(model, MODEL["name"])
        self.assertEqual(messages, [{"role": "user", "content": orbit.brief()}])
        self.assertNotIn("tools", options)
        self.assertEqual(options["profile"], {"response_format": "json", "seed": 42, "thinking": False})
        self.assertEqual((options["context"], options["max_new_tokens"], options["temperature"]), (4096, 1024, 0))
        self.assertFalse(schema["additionalProperties"])
        for key in SOLUTION:
            self.assertEqual(set(schema["properties"][key]["enum"]), set(orbit.HANDLERS))
        client.event.emit({"type": "token", "text": "{}"})
        self.assertFalse(self.results)
        client.respond(SOLUTION)
        self.assertTrue(client.closed)
        self.assertEqual(self.results[0]["steps"][0]["patch"], SOLUTION)
        self.assertEqual(self.roles, ["Solo"])

    def test_three_independent_proposals_then_lead_can_correct(self):
        client = self.launch(4)
        votes = [{"previous": "home"}, {"next": "forward"}, {"save": "flip"}]
        for vote in votes:
            _, messages, options, schema = client.calls[-1]
            self.assertEqual(schema["required"], list(vote))
            self.assertEqual(len(messages), 1)
            self.assertNotIn("Proposals:", messages[0]["content"])
            self.assertNotIn("tools", options)
            client.respond(vote)
        self.assertEqual(self.roles, ["Previous", "Next", "Save", "Lead"])
        lead = client.calls[-1][1][0]["content"]
        self.assertEqual(json.loads(lead.split("Proposals: ")[1]), votes)
        self.assertEqual([call[2]["max_new_tokens"] for call in client.calls], [192, 192, 192, 448])
        self.assertFalse(self.results)
        client.respond(SOLUTION)
        steps = self.results[0]["steps"]
        self.assertEqual([s["patch"] for s in steps], [*votes, SOLUTION])
        self.assertEqual(sum(step["limit"] for step in steps), orbit.LIMIT)
        self.assertFalse(self.errors)

    def test_wrong_but_valid_bindings_are_scored_as_supplied(self):
        incorrect = dict(SOLUTION, save="home")
        self.launch(1).respond(incorrect)
        self.assertEqual(self.results[0]["steps"][0]["patch"], incorrect)

    def test_rejects_duplicates_unknown_handlers_and_extra_fields(self):
        for raw in ('{"next":"forward","next":"back"}', '{"next":"run()"}', '{"next":"__proto__"}',
                    '{"next":"back","save":"flip"}', '{"next":null}', '[]', '{}', 'not JSON'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                orbit.read_patch(raw, ("next",))

    def test_bad_partial_or_stopped_answer_never_applies(self):
        for reply, options in [(SOLUTION, {"limit": True}), (SOLUTION, {"cancelled": True}),
                               ({"previous": "back"}, {}), (dict(SOLUTION, save="unknown"), {})]:
            client = self.launch(1)
            client.respond(reply, **options)
            self.assertTrue(client.closed)
            self.assertFalse(self.results)
        self.assertEqual(len(self.errors), 4)

    def test_stop_restart_ignores_late_messages_from_the_old_request(self):
        old = self.launch(1)
        self.run_model.cancel()
        self.assertTrue(old.closed)
        new = self.launch(1)
        old.respond(dict(SOLUTION, next="home"))
        old.failed.emit("stale error")
        self.assertFalse(self.results or self.errors)
        self.assertIs(self.run_model.client, new)
        new.respond(SOLUTION)
        self.assertEqual(len(self.results), 1)

    def test_late_duplicate_cannot_finish_a_different_specialist(self):
        client = self.launch(4)
        client.respond({"previous": "back"})
        client.respond({"previous": "back"}, serial=1)
        self.assertFalse(self.results or self.errors)
        self.assertEqual(self.roles, ["Previous", "Next"])
        client.respond({"next": "forward"})
        self.assertEqual(self.roles[-1], "Save")

    def test_start_failure_is_reported_once_and_recoverable(self):
        def refuse(client, *args, **kwargs):
            client.failed.emit("Unavailable")
            return False

        with patch.object(FakeClient, "generate", refuse):
            self.run_model.start(ENDPOINT, MODEL, 4)
        self.assertIsNone(self.run_model.client)
        self.assertEqual(self.errors, ["Unavailable"])
        self.launch(1).respond(SOLUTION)
        self.assertEqual(len(self.results), 1)

    def test_recorded_pair_replays_the_same_task_and_budget(self):
        page = orbit.PAGE.read_text(encoding="utf-8")
        data = json.loads(page.split('<script id="receipt" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(data["budget"], orbit.LIMIT)
        self.assertEqual(data["seed"], orbit.SEED)
        for n in (1, 4):
            client = self.launch(n)
            steps = data[str(n)]["steps"]
            self.assertEqual(len(steps), n)
            for step in steps:
                self.assertTrue(client.calls[-1][1][0]["content"].startswith(orbit.brief()))
                self.assertEqual(client.calls[-1][2]["max_new_tokens"], step["limit"])
                client.respond(step["patch"])
            self.assertEqual(self.results[-1]["steps"][-1]["patch"], SOLUTION)


if __name__ == "__main__":
    unittest.main()
