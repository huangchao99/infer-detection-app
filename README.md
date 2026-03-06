# infer-server 目标检测显示客户端

基于 **infer-server**（C++ 视频推理服务）的简易 Python 客户端：填写 RTSP 地址、模型与标签路径以及要检测的目标类别后，启动程序即可在本地窗口显示 RTSP 视频，并在检测到的目标上绘制方框。

## 依赖

- 已在本机启动 **infer_server**（C++ 服务），并开启 REST API 与 ZeroMQ 输出。
- Python 3.7+

## 安装

推荐使用 **venv 虚拟环境**，避免依赖与系统或其他项目冲突：

```bash
cd /home/hzhy/infer_detection_app
python3 -m venv venv
source venv/bin/activate   # Linux/macOS；Windows: venv\Scripts\activate
pip install -r requirements.txt
```

之后每次运行前先激活环境：`source venv/bin/activate`，再执行 `python main.py`。

若不需要隔离，也可在项目目录下直接执行：`pip install -r requirements.txt`。

## 配置

编辑 `config.py`，填写以下必要信息：

| 配置项 | 说明 |
|--------|------|
| `RTSP_URL` | RTSP 视频流地址 |
| `CAM_ID` | 本路流在 infer-server 中的摄像头 ID |
| `MODEL_PATH` | RKNN 模型文件绝对路径（如 `yolov5.rknn`）|
| `LABELS_FILE` | 类别标签文件路径（每行一个类别名）|
| `TARGET_CLASSES` | 要显示的目标类别列表，如 `["person", "car"]`，留空则显示全部 |
| `API_BASE_URL` | infer-server REST API 地址，默认 `http://127.0.0.1:8080/api` |
| `ZMQ_ENDPOINT` | ZeroMQ 结果订阅地址，默认 `tcp://127.0.0.1:5555`（与 server 端 TCP 一致，无需 sudo）|

可选：`MODEL_TYPE`（yolov5 / yolov8 / yolov11）、`CONF_THRESHOLD`、`NMS_THRESHOLD`、`FRAME_SKIP`、`PREVIEW_INTERVAL` 等见 `config.py` 内注释。

## 运行

1. 先启动 infer_server（建议使用 jemalloc）：

   ```bash
   sudo LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2 \
     /path/to/infer_server /path/to/config/server.json
   ```

2. 再运行本客户端（若使用 venv，请先 `source venv/bin/activate`）：

   ```bash
   python3 main.py
   ```

3. 窗口中将显示 RTSP 画面，检测到的目标（或仅 `TARGET_CLASSES` 中的类别）会用绿色方框标出，按 **Q** 或 **ESC** 退出。

## 目录结构

```
/home/hzhy/infer_detection_app/
├── config.py       # 配置（RTSP、模型、标签、目标类别、服务器地址等）
├── main.py         # 主程序：添加流、订阅 ZMQ、拉取预览并绘制检测框
├── requirements.txt
├── venv/           # 可选，虚拟环境目录（创建后出现）
└── README.md
```

## 说明

- 检测由 infer-server 在 NPU 上完成；本程序只负责通过 REST 添加流、通过 ZMQ 接收检测结果，并在拉取的预览图上绘制方框。
- 若 infer-server 与本程序不在同一台机器，请将 `API_BASE_URL` 和 `ZMQ_ENDPOINT` 改为服务器 IP（ZMQ 需在 server 配置中启用 TCP 并开放端口）。
