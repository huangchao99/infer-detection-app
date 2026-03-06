# -*- coding: utf-8 -*-
"""
基于 infer-server 的简易目标检测显示程序。
先在本机启动 infer_server，在 config.py 中填写 RTSP、模型、标签及要检测的目标后运行本程序，
将显示 RTSP 视频画面并在检测到的目标上绘制方框。
"""

import sys
import time
import threading
import requests
import zmq
import cv2
import numpy as np

import config


# 全局：最新一帧的检测结果（由 ZMQ 线程写入）
_latest_result = None
_result_lock = threading.Lock()


def add_stream():
    """通过 REST API 向 infer-server 添加视频流。"""
    url = f"{config.API_BASE_URL}/streams"
    data = {
        "cam_id": config.CAM_ID,
        "rtsp_url": config.RTSP_URL,
        "frame_skip": config.FRAME_SKIP,
        "models": [
            {
                "model_path": config.MODEL_PATH,
                "task_name": "detection",
                "model_type": config.MODEL_TYPE,
                "input_width": config.MODEL_INPUT_WIDTH,
                "input_height": config.MODEL_INPUT_HEIGHT,
                "conf_threshold": config.CONF_THRESHOLD,
                "nms_threshold": config.NMS_THRESHOLD,
                "labels_file": config.LABELS_FILE or "",
            }
        ],
    }
    try:
        r = requests.post(url, json=data, timeout=10)
        out = r.json()
        if out.get("code") == 0:
            print(f"[OK] 已添加流: {config.CAM_ID}")
            return True
        if out.get("code") == 409:
            print(f"[提示] 流已存在，将复用: {config.CAM_ID}")
            return True
        print(f"[错误] 添加流失败: {out.get('message', r.text)}")
        return False
    except requests.RequestException as e:
        print(f"[错误] 请求 infer-server 失败: {e}")
        return False


def delete_stream():
    """删除本路流（退出时可选调用）。"""
    url = f"{config.API_BASE_URL}/streams/{config.CAM_ID}"
    try:
        r = requests.delete(url, timeout=5)
        if r.status_code == 200 and r.json().get("code") == 0:
            print(f"[OK] 已删除流: {config.CAM_ID}")
    except Exception as e:
        print(f"[提示] 删除流时出错: {e}")


def zmq_subscriber_thread():
    """后台线程：订阅 ZMQ 推理结果，只保留当前 cam_id 的最新一帧结果。"""
    global _latest_result
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.connect(config.ZMQ_ENDPOINT)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    print(f"[ZMQ] 已连接: {config.ZMQ_ENDPOINT}")

    while True:
        try:
            msg = sock.recv_json()
            if msg.get("cam_id") != config.CAM_ID:
                continue
            with _result_lock:
                _latest_result = msg
        except zmq.ZMQError as e:
            print(f"[ZMQ] 错误: {e}")
            break
        except Exception as e:
            print(f"[ZMQ] 异常: {e}")
    sock.close()
    ctx.term()


def get_latest_detections():
    """获取当前缓存的最新检测结果（仅本 cam_id）。"""
    with _result_lock:
        if _latest_result is None:
            return None
        return dict(_latest_result)


def _debug_log(force, last_ts, interval_sec=1.0):
    """是否应在本帧打印调试日志（节流）。"""
    if not getattr(config, "DEBUG_DRAW", False):
        return False
    if force:
        return True
    now = time.time()
    if now - last_ts >= interval_sec:
        return True
    return False


def fetch_preview():
    """从 infer-server 拉取最新预览图，返回 (numpy BGR 图, 宽度, 高度) 或 (None, 0, 0)。"""
    url = f"{config.API_BASE_URL}/cache/image"
    params = {"stream_id": config.CAM_ID, "latest": "true"}
    try:
        r = requests.get(url, params=params, timeout=5)
        if r.status_code != 200:
            return None, 0, 0
        arr = np.frombuffer(r.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, 0, 0
        # 使用实际解码尺寸，保证与 ZMQ bbox 缩放一致（bbox 为 original_width/original_height 坐标系）
        w = img.shape[1]
        h = img.shape[0]
        return img, w, h
    except Exception as e:
        return None, 0, 0


def collect_detections_for_draw(frame_result, target_classes, debug_callback=None):
    """
    从 FrameResult 中收集要绘制的检测框。
    target_classes 为空表示全部绘制；否则只绘制类别名在其中的检测。
    返回 (list of (class_name, confidence, x1, y1, x2, y2), orig_w, orig_h)。
    debug_callback(dets, orig_w, orig_h) 若提供则用于调试输出。
    """
    if not frame_result or "results" not in frame_result:
        if debug_callback:
            debug_callback([], 1, 1, frame_result)
        return [], 1, 1
    try:
        orig_w = int(frame_result.get("original_width") or 1)
        orig_h = int(frame_result.get("original_height") or 1)
    except (TypeError, ValueError):
        orig_w, orig_h = 1, 1
    if orig_w <= 0 or orig_h <= 0:
        orig_w, orig_h = 1, 1
    out = []
    for res in frame_result.get("results", []):
        for d in res.get("detections", []):
            name = d.get("class_name", "")
            if target_classes and name not in target_classes:
                continue
            b = d.get("bbox")
            if not b or not isinstance(b, dict):
                continue
            try:
                x1 = float(b.get("x1", 0))
                y1 = float(b.get("y1", 0))
                x2 = float(b.get("x2", 0))
                y2 = float(b.get("y2", 0))
            except (TypeError, ValueError):
                continue
            conf = float(d.get("confidence", 0))
            out.append((name, conf, x1, y1, x2, y2))
    if debug_callback:
        debug_callback(out, orig_w, orig_h, frame_result)
    return out, orig_w, orig_h


def draw_detections(img, img_w, img_h, dets_with_meta, debug_lines=None):
    """在图像上绘制检测框。dets_with_meta = (list_of_dets, orig_w, orig_h)。debug_lines 用于收集本帧绘制信息供调试。"""
    dets, orig_w, orig_h = dets_with_meta
    if not dets or orig_w <= 0 or orig_h <= 0:
        return
    scale_x = img_w / orig_w
    scale_y = img_h / orig_h
    for name, conf, x1, y1, x2, y2 in dets:
        px1 = int(x1 * scale_x)
        py1 = int(y1 * scale_y)
        px2 = int(x2 * scale_x)
        py2 = int(y2 * scale_y)
        if debug_lines is not None:
            debug_lines.append((name, conf, px1, py1, px2, py2))
        color = (0, 255, 0)  # BGR 绿色
        cv2.rectangle(img, (px1, py1), (px2, py2), color, config.BOX_THICKNESS)
        if config.SHOW_LABELS:
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (px1, py1 - th - 4), (px1 + tw, py1), color, -1)
            cv2.putText(
                img, label, (px1, py1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )


def fit_display_size(img, target_w, target_h):
    """
    将图像缩放到目标显示尺寸内，保持宽高比。
    target_w 或 target_h 为 0 时表示不限制该方向；均为 0 时返回原图。
    返回 (显示用图像, 显示宽度, 显示高度)。
    """
    h, w = img.shape[:2]
    if not target_w and not target_h:
        return img, w, h
    if target_w and target_h:
        scale = min(target_w / w, target_h / h)
    elif target_w:
        scale = target_w / w
    else:
        scale = target_h / h
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    out = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return out, new_w, new_h


def is_black_or_tiny(img, min_side=10, mean_thresh=15):
    """判断图像是否全黑或尺寸过小，此类帧不显示。"""
    h, w = img.shape[:2]
    if w < min_side or h < min_side:
        return True
    if np.mean(img) < mean_thresh:
        return True
    return False


def main():
    print("使用 config.py 中的 RTSP、模型、标签与目标类别。")
    print("请确保 infer_server 已启动（建议使用 jemalloc）。")
    print()

    if not add_stream():
        sys.exit(1)

    # 启动 ZMQ 订阅线程
    t = threading.Thread(target=zmq_subscriber_thread, daemon=True)
    t.start()

    # 等待首帧与推理结果
    time.sleep(2)
    if get_latest_detections() is None:
        print("[提示] 未收到 ZMQ 推理结果。若 infer_server 使用 sudo 启动且 ZMQ 为 ipc:// 地址，")
        print("       普通用户无法连接该 IPC 套接字。可选：")
        print("       1) 用 sudo 运行本程序: sudo python3 main.py")
        print("       2) 或在 infer_server 的 server.json 中改为 zmq_endpoint: \"tcp://0.0.0.0:5555\"，")
        print("          本程序 config.py 中设置 ZMQ_ENDPOINT = \"tcp://127.0.0.1:5555\"")
        print()

    win_name = "infer-server 目标检测"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    first_size = True
    debug = getattr(config, "DEBUG_DRAW", False)
    last_log_time = 0.0
    frame_count = 0

    try:
        while True:
            img, img_w, img_h = fetch_preview()
            if img is None:
                if debug and _debug_log(False, last_log_time):
                    print("[DEBUG] fetch_preview: 未获取到图像 (None)")
                    last_log_time = time.time()
                time.sleep(0.5)
                continue
            if is_black_or_tiny(img):
                time.sleep(0.2)
                continue
            frame_count += 1
            result = get_latest_detections()

            # 调试用：收集 ZMQ 结果与 collect 输出
            debug_collect = {}
            def _on_collect(dets, ow, oh, fr):
                debug_collect["dets"] = dets
                debug_collect["orig_w"] = ow
                debug_collect["orig_h"] = oh
                debug_collect["result_keys"] = list(fr.keys()) if fr else []
                debug_collect["original_width"] = fr.get("original_width") if fr else None
                debug_collect["original_height"] = fr.get("original_height") if fr else None
                debug_collect["results_len"] = len(fr.get("results", [])) if fr else 0
                if fr and fr.get("results"):
                    debug_collect["first_result_detections"] = len(fr["results"][0].get("detections", []))

            dets_with_meta = collect_detections_for_draw(
                result, config.TARGET_CLASSES,
                debug_callback=_on_collect if debug else None,
            )
            debug_draw_lines = []
            draw_detections(img, img_w, img_h, dets_with_meta, debug_lines=debug_draw_lines if debug else None)

            if debug and _debug_log(False, last_log_time):
                print("[DEBUG] ----- 每秒调试输出 -----")
                print(f"[DEBUG] 预览图: img.shape={img.shape}, img_w={img_w}, img_h={img_h}")
                print(f"[DEBUG] ZMQ result: {'有' if result is not None else '无'}")
                if result is not None:
                    print(f"[DEBUG]   result 顶层 keys: {list(result.keys())}")
                    print(f"[DEBUG]   original_width={result.get('original_width')}, original_height={result.get('original_height')}")
                    print(f"[DEBUG]   len(results)={len(result.get('results', []))}")
                    for i, res in enumerate(result.get("results", [])[:2]):
                        dets = res.get("detections", [])
                        print(f"[DEBUG]   results[{i}] task_name={res.get('task_name')}, len(detections)={len(dets)}")
                        for j, d in enumerate(dets[:3]):
                            b = d.get("bbox") or {}
                            print(f"[DEBUG]     det[{j}] class_name={d.get('class_name')!r} bbox={b}")
                print(f"[DEBUG] collect 输出: len(dets)={len(debug_collect.get('dets', []))}, orig_w={debug_collect.get('orig_w')}, orig_h={debug_collect.get('orig_h')}")
                for i, (name, conf, px1, py1, px2, py2) in enumerate(debug_draw_lines[:5]):
                    print(f"[DEBUG] draw 像素坐标[{i}]: {name} conf={conf:.2f} (x1,y1,x2,y2)=({px1},{py1},{px2},{py2})")
                if not debug_draw_lines and debug_collect.get("dets"):
                    print("[DEBUG] 有检测但 draw 未画框，请检查 scale 或坐标是否越界")
                last_log_time = time.time()

            # 再缩放到显示尺寸（小图放大、大图缩小）
            display_img, disp_w, disp_h = fit_display_size(
                img,
                getattr(config, "DISPLAY_WIDTH", 0),
                getattr(config, "DISPLAY_HEIGHT", 0),
            )
            if first_size:
                cv2.resizeWindow(win_name, disp_w, disp_h)
                first_size = False
            cv2.imshow(win_name, display_img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            time.sleep(max(0, config.PREVIEW_INTERVAL))
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        # 可选：退出时删除流
        delete_stream()

    print("已退出。")


if __name__ == "__main__":
    main()
