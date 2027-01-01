"""Run with python -m unittest tests.test_incident -v."""
import unittest

from workbench.diagnosis import interpret
from workbench.incident import advance


class IncidentTest(unittest.TestCase):
    def setUp(self):
        self.case, _, _ = advance("SV660N 过流，之前好像有超调", ["MD500"])

    def test_short_turns_keep_explicit_model(self):
        self.assertIsNone(interpret("减速时报", []))
        current = self.case
        for text in ["X轴减速时报", "E201.4", "昨天改了增益", "带载", "继续"]:
            current, query, reset = advance(text, ["MD500"], current)
            self.assertFalse(reset)
            self.assertEqual(interpret(query, [])["models"], ["SV660N"])
        self.assertEqual(current.axis, "X轴")
        self.assertEqual(current.phase, "减速")
        self.assertEqual(current.change, "改了增益")
        self.assertEqual(current.alarm, "E201.4")
        self.assertEqual(current.symptoms, "过流 超调")
        self.assertEqual(self.case.alarm, "")

    def test_corrected_observations(self):
        first, _, _ = advance("加速 E201.4", [], self.case)
        corrected, query, _ = advance("不是加速，是减速，报码更正为E201.2", [], first)
        self.assertEqual(corrected.phase, "减速")
        self.assertEqual(corrected.alarm, "E201.2")
        self.assertNotIn("E201.4", query)

    def test_device_change_starts_new_record(self):
        current, query, reset = advance("MD500 欠压报警", [], self.case)
        self.assertTrue(reset)
        self.assertEqual(current.symptoms, "欠压")
        self.assertNotIn("SV660N", query)

    def test_axis_change(self):
        first, _, _ = advance("X轴 E201.4", [], self.case)
        current, _, reset = advance("Y轴报警", [], first)
        self.assertTrue(reset)
        self.assertEqual(current.alarm, "")

    def test_leave_case(self):
        for question in ["看看SV660N铭牌", "PID 是什么", "SV660N 和 MD500 报警区别"]:
            self.assertEqual(advance(question, [], self.case), (None, question, True))
