import unittest

from harness.tool import Tool, ToolContext, ToolRegistry, ToolResult


class EchoTool(Tool):
    name = "echo"
    description = "echo text"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, text, **kwargs):
        return f"echo:{text}"


class ToolRegistryTests(unittest.TestCase):
    def test_register_get_schema_and_list(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        self.assertIn("echo", registry)
        self.assertEqual(registry.list_tools(), ["echo"])
        self.assertIsInstance(registry.get("echo"), EchoTool)
        self.assertIsNone(registry.get("missing"))
        schema = registry.get_schemas()[0]
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "echo")

    def test_duplicate_registration_is_rejected(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        with self.assertRaises(ValueError):
            registry.register(EchoTool())

    def test_tool_without_name_is_rejected(self):
        class Nameless(Tool):
            pass

        with self.assertRaises(ValueError):
            ToolRegistry().register(Nameless())

    def test_base_execute_wraps_string_and_passes_context(self):
        tool = EchoTool()
        result = tool.execute({"text": "hi"}, ToolContext(run_id="r", original_question="q"))
        self.assertIsInstance(result, ToolResult)
        self.assertEqual(result.content, "echo:hi")

    def test_base_execute_accepts_tool_result(self):
        class ResultTool(Tool):
            name = "result"
            description = "returns ToolResult"
            parameters = {"type": "object", "properties": {}}

            def run(self, **kwargs):
                return ToolResult(content="ok", data={"n": 1})

        result = ResultTool().execute({})
        self.assertEqual(result.content, "ok")
        self.assertEqual(result.data, {"n": 1})


if __name__ == "__main__":
    unittest.main()
