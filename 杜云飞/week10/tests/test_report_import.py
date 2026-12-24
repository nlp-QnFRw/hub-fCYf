import unittest
from io import BytesIO
from zipfile import ZipFile

from workbench.report_import import extract


def archive(parts):
    data = BytesIO()
    with ZipFile(data, "w") as file:
        for name, content in parts.items():
            file.writestr(name, content)
    return data.getvalue()


def configuration(model):
    return f"""<slide><tbl>
    <tr><tc/><tc><t>X轴1</t></tc><tc><t>X轴2</t></tc></tr>
    <tr><tc><t>驱动器型号</t></tc><tc><t>{model}</t></tc><tc><t>SV630NS2R8I</t></tc></tr>
    </tbl></slide>"""


class ReportTest(unittest.TestCase):
    def test_runs_and_repeated_axes(self):
        document = """<doc><p><t>设备名称：测试机</t></p>
            <p><t>X轴: S V</t><t>630 AS2R8I + MS1H4-40B30CB</t></p>
            <p><t>Y轴: SV630AS2R8I + MS1H4-40B30CB</t></p></doc>"""
        result = extract("示例机械测试机.docx", archive({"word/document.xml": document}))
        self.assertEqual(result["maker"], "示例机械")
        self.assertEqual(result["machine"], "测试机")
        self.assertEqual([n["axis"] for n in result["nodes"] if n["model"]=="SV630AS2R8I"], ["X","Y"])
        self.assertEqual(len(result["links"]), 4)
        self.assertTrue(all(link["review"] for link in result["links"]))

    def test_conflicting_versions_are_preserved(self):
        data = archive({"ppt/slides/slide2.xml":configuration("SV630C"),
                        "ppt/slides/slide10.xml":configuration("SV630NS2R8I")})
        result = extract("样例.pptx", data)
        self.assertEqual([v[0] for v in result["alternatives"]["X1"]],["SV630C","SV630NS2R8I"])
        self.assertEqual(sum("冲突" in w for w in result["warnings"]),1)
        self.assertEqual(len(result["nodes"]),3)

    def test_unknown_report_does_not_invent_configuration(self):
        data = archive({"word/document.xml":"<doc><p><t>无产品清单</t></p></doc>"})
        result = extract("无配置.docx", data)
        self.assertEqual(result["nodes"], [])
        self.assertEqual(result["links"], [])
        self.assertTrue(result["warnings"])

