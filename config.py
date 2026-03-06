# -*- coding: utf-8 -*-
"""
infer-server 目标检测客户端配置
在此填写 RTSP 地址、模型路径、标签文件及要检测的目标类别。
"""

# ------------------------- 视频流 -------------------------
# RTSP 视频流地址
RTSP_URL = "rtsp://admin:hifleet321@192.168.254.124:554/Streaming/Channels/101"

# 本路流在 infer-server 中的摄像头 ID（可随意命名）
CAM_ID = "cam05"

# ------------------------- 模型与标签 -------------------------
# RKNN 模型文件绝对路径
MODEL_PATH = "/home/hzhy/yolo11n-rk3576.rknn"

# 类别标签文件路径（每行一个类别名，顺序与模型训练时一致）
LABELS_FILE = "/home/hzhy/yolo11n-labels.txt"

# 模型类型: yolov5 / yolov8 / yolov11
MODEL_TYPE = "yolov11"

# 模型输入尺寸（需与导出 RKNN 时一致）
MODEL_INPUT_WIDTH = 640
MODEL_INPUT_HEIGHT = 640

# 置信度阈值 (0.0~1.0)，低于此值的检测不输出
CONF_THRESHOLD = 0.25

# NMS 阈值 (0.0~1.0)
NMS_THRESHOLD = 0.45

# ------------------------- 要检测的目标 -------------------------
# 只显示以下类别（留空表示显示全部类别）
# 示例: 只检测人和车 -> ["person", "car"]
# 类别名需与 LABELS_FILE 中的名称一致（大小写敏感）
TARGET_CLASSES = []

# ------------------------- infer-server 连接 -------------------------
# REST API 地址（与 server.json 中 http_port 一致）
API_BASE_URL = "http://127.0.0.1:8080/api"

# ZeroMQ 结果订阅地址（与 server.json 中 zmq_endpoint 一致，本机 TCP 无需 sudo）
ZMQ_ENDPOINT = "tcp://127.0.0.1:5555"

# ------------------------- 显示与性能 -------------------------
# 每 N 帧做一次推理（frame_skip，越大越省算力、延迟越高）
FRAME_SKIP = 2

# 预览刷新间隔（秒），越小越流畅、CPU 占用越高
PREVIEW_INTERVAL = 0.033  # ~30 FPS

# 检测框线条粗细
BOX_THICKNESS = 2

# 是否在框旁显示类别名和置信度
SHOW_LABELS = True

# 调试：为 True 时每秒打印一次预览尺寸、ZMQ 结果、检测框数量与坐标，便于排查画框问题
DEBUG_DRAW = True
