import threading
import unittest

from harness.events import EventLog, make_event_emitter


class EventLogTests(unittest.TestCase):
    def test_append_assigns_monotonic_seq_and_after_filters(self):
        log = EventLog()
        first = log.append("a", "run-1", {"x": 1})
        second = log.append("b", "run-1", {"x": 2})
        third = log.append("c", "run-2", {})

        self.assertEqual([first.seq, second.seq, third.seq], [1, 2, 3])
        self.assertEqual(sorted(e.seq for e in log.all()), [1, 2, 3])
        self.assertEqual([e.seq for e in log.after(1)], [2, 3])
        self.assertEqual(log.all()[0].to_dict()["type"], "a")

    def test_make_event_emitter_writes_to_log(self):
        log = EventLog()
        emit = make_event_emitter(log, "run-9")
        emit("llm.request", {"round": 1})
        events = log.all()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].run_id, "run-9")
        self.assertEqual(events[0].data["round"], 1)

    def test_concurrent_appends_do_not_duplicate_seq(self):
        log = EventLog()

        def worker():
            for _ in range(30):
                log.append("x", "run", {})

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        events = log.all()
        self.assertEqual(len(events), 120)
        self.assertEqual(sorted(e.seq for e in events), list(range(1, 121)))


if __name__ == "__main__":
    unittest.main()
