OFFICIAL = "https://www.inovance.com"
SOLUTIONS = f"{OFFICIAL}/portal/solution/star"
DOWNLOADS = f"{OFFICIAL}/portal/serviceSupport/download"

DEVICES = {
    "servo": {"name": "伺服驱动", "models": ["SV660", "SV660N", "SV660P", "SV630", "IS620N"]},
    "inverter": {"name": "变频器", "models": ["MD500", "MD520", "MD290", "MD310"]},
    "plc": {"name": "PLC / 控制器", "models": ["AM600", "AM400", "H5U", "H3U"]},
    "hmi": {"name": "人机界面", "models": ["IT7000", "IT7000S"]},
    "io": {"name": "远程 I/O", "models": ["GL10", "GL20"]},
}

INDUSTRIES = ["包装机械", "纺织机械", "木工机械", "玻璃机械", "机床",
              "锂电设备", "光伏设备", "物流与仓储", "印刷机械", "其他通用自动化"]

COURSES = [
    {"title": "电气与信号基础", "lessons": ["三相电机与变频调速", "编码器与反馈信号", "工业现场 EMC"]},
    {"title": "控制与运动", "lessons": ["PID 控制与整定", "伺服电流环、速度环与位置环", "EtherCAT 与 PLC 运动控制"]},
    {"title": "调试与现场排障", "lessons": ["伺服振动与机械共振", "SV660 系列过流报警", "变频器故障诊断"]},
]

ROLES = {"customer": "客户", "engineer": "应用工程师", "presales": "售前工程师"}
