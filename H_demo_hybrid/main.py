"""MaixCAM / MaixCAM2 钢珠混合识别与图传。

正常帧使用 NPU YOLO26；丢失时才启用轻量模板跟踪、亮度归一化复检和
低频全画面模板重定位。程序只识别和发送位置，不参与运动控制。

程序结构（自上而下）：
    1. 功能开关区          —— 调试显示、WebRTC 图传、镜头矫正等总开关；
    2. 模型与标定区        —— 按设备选模型、加载 YOLO26、定义厘米标定轴；
    3. 工具函数            —— 调试打印、打包发送协议帧、画安装辅助线；
    4. 硬件初始化          —— 相机、显示器、跟踪器、滤波器、WebRTC；
    5. 主循环              —— 读帧 → 检测 → 滤波换算 → 绘制 → 发送 → 显示。
"""

from maix import app, camera, display, image, nn, sys, time

from ball_position import (
    AdaptiveAlphaBetaFilter,
    axis_point,
    position_from_pixel,
    validate_calibration,
)
from hybrid_tracker import HybridBallTracker


# ============================== 功能开关 ==============================
# 这一组全局开关控制程序的可观察行为，改完重新上电即生效。

DEBUG_LOG = False     # True：往终端打印每帧的来源和耗时
DRAW_DEBUG = True     # True：在画面上叠加调用数字（候选框数、模板分、耗时）
SHOW_FPS = False      # True：在画面右上角显示 FPS
PRINT_FPS = True      # True：每秒打印一次 FPS、总帧数和识别来源统计
FPS_PRINT_INTERVAL_MS = 1000
USE_WEBRTC = True     # True：启动 WebRTC 图传，浏览器里远程看画面
PRINT_PROTOCOL = False  # True：把 $BALL 协议帧打印到终端（调试串口协议时用）
LENS_CORR_ENABLE = False  # True：启用镜头畸变矫正（广角镜头桶形畸变）
LENS_CORR_STRENGTH = 0.6  # 矫正强度，越大矫正越狠（0~1 常用范围）

# dual_buff=False：检测结果对应当前输入帧，降低位置反馈延迟。
# dual_buff 双缓冲会让"当前结果"实际滞后一帧，换更低延迟；
# 代价是检测和采集无法流水线并行，吞吐略降。
LOW_LATENCY_MODE = True


# ============================== 模型与标定 ==============================

# 两种设备用不同输入尺寸训练的模型（.mud 是 MaixCAM 的模型描述文件）：
#   MaixCAM  为 480x160 输入；
#   MaixCAM2 为 640x160 输入（NPU 更强，分辨率更高）。
MAIXCAM_MODEL_PATH = (
    "models/yolo26_all_maixcam_yolo26_480_160/yolo26_all.mud"
)
MAIXCAM2_MODEL_PATH = (
    "models/yolo26_all_maixcam2_yolo26_640_160/yolo26_all.mud"
)


def model_path_for_device(device_name):
    """按设备名返回对应的模型路径。

    参数:
        device_name: sys.device_name() 返回的设备型号字符串。

    返回:
        对应的 .mud 模型路径。

    异常:
        ValueError: 不认识的设备型号（防止在错误设备上加载错误模型）。
    """
    # 统一小写并去掉首尾空格，容错处理大小写差异。
    normalized = device_name.strip().lower()
    if normalized == "maixcam2":
        return MAIXCAM2_MODEL_PATH
    if normalized in ("maixcam", "maixcam-pro", "maixcam_pro"):
        return MAIXCAM_MODEL_PATH
    # 未知设备直接报错，避免静默加载错误模型后检测全为空。
    raise ValueError("unsupported device: {}".format(device_name))


# ---- 加载 YOLO26 检测器（NPU 推理）----
# dual_buff：双缓冲模式。True 时采集与推理流水线并行（吞吐高但
# 结果滞后一帧）；这里按 LOW_LATENCY_MODE 取反，优先低延迟。
detector = nn.YOLO26(
    model=model_path_for_device(sys.device_name()),
    dual_buff=not LOW_LATENCY_MODE,
)

# 模型输入的宽高，也就是程序处理的帧分辨率。
FRAME_WIDTH = detector.input_width()
FRAME_HEIGHT = detector.input_height()

# ---- 厘米标定轴 ----
# 青色线只帮助安装和完成厘米换算，不限制识别必须在线上。
# 轴是画面水平中线：起点 (5, 高/2)，终点 (宽-5, 高/2)，
# 对应物理 0.0cm ~ 25.0cm。钢珠像素位置垂直投影到这条轴上，
# 再线性换算成厘米（见 ball_position.position_from_pixel）。
AXIS_START_PX = (5, FRAME_HEIGHT // 2)
AXIS_END_PX = (FRAME_WIDTH - 5, FRAME_HEIGHT // 2)
AXIS_START_CM = 0.0
AXIS_END_CM = 25.0


def debug_print(message):
    """受 DEBUG_LOG 开关控制的打印函数：关着时什么都不做。"""
    if DEBUG_LOG:
        print(message)


def send_ball_result(valid, position_cm, velocity_pixel_s, quality, now_ms):
    """准备发送给主控的数据；这里不执行任何运动控制。

    协议格式（一行一帧，以 \\n 结尾）：
        有效: $BALL,1,<cm>,<速度>,<质量分>,<时间戳>*
        无效: $BALL,0,0,0,0,<时间戳>*

    参数:
        valid:            本帧是否检测到钢珠。
        position_cm:      换算后的厘米位置。
        velocity_pixel_s: 滤波后的速度（像素/秒）。
        quality:          结果质量分（YOLO/模板的得分）。
        now_ms:           时间戳，方便主控排查时序问题。
    """
    if valid:
        # 位置保留 3 位小数，速度/质量保留 1~3 位，时间戳取整。
        payload = "$BALL,1,{:.3f},{:.1f},{:.3f},{}*\n".format(
            position_cm, velocity_pixel_s, quality, now_ms
        )
    else:
        # 未检测到：各数值填 0，只保留时间戳表示"还在跑"。
        payload = "$BALL,0,0,0,0,{}*\n".format(now_ms)

    # ====================== 在这里发送给主控 ======================
    # 初始化串口对象 serial 后，取消下一行注释：
    # serial.write_str(payload)
    # ==============================================================
    # （预留的串口发送位置：本示例只生成 payload，不真正发出去；
    #   打开 PRINT_PROTOCOL 可先在终端验证帧格式是否正确。）
    if PRINT_PROTOCOL:
        print(payload, end="")


def draw_installation_axis(frame):
    """在画面上画出青色标定轴和两端十字标记。

    仅供安装对位和调试观察：钢珠的黄色投影十字应该落在这条线上，
    线本身不限制识别范围。
    """
    # 青色 (0, 220, 255)。
    axis_color = image.Color.from_rgb(0, 220, 255)

    # 画连接起止点的线段，线宽 2。
    frame.draw_line(
        AXIS_START_PX[0],
        AXIS_START_PX[1],
        AXIS_END_PX[0],
        AXIS_END_PX[1],
        axis_color,
        2,
    )
    # 两端各画一个十字（大小 7，线宽 2），标记标定端点。
    frame.draw_cross(AXIS_START_PX[0], AXIS_START_PX[1], axis_color, 7, 2)
    frame.draw_cross(AXIS_END_PX[0], AXIS_END_PX[1], axis_color, 7, 2)


# 启动即校验标定参数：端点在画面内、端点不重合、物理起止不同。
# 任何问题都在这里抛 ValueError 快速失败，而不是等到换算时出错。
validate_calibration(
    AXIS_START_PX,
    AXIS_END_PX,
    AXIS_START_CM,
    AXIS_END_CM,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)

# ============================== 硬件与组件初始化 ==============================

# 摄像头：分辨率 = 模型输入尺寸，像素格式跟随检测器要求。
cam = camera.Camera(FRAME_WIDTH, FRAME_HEIGHT, detector.input_format())

# 显示器：MaixCAM 自带屏幕的输出端。
disp = display.Display()

# 混合跟踪器：封装 YOLO + 模板 + 增强检测的全部补救逻辑。
tracker = HybridBallTracker(detector, FRAME_WIDTH, FRAME_HEIGHT)

# 位置滤波器：对跟踪器输出的中心点做低延迟平滑，抑制抖动。
position_filter = AdaptiveAlphaBetaFilter()

# ---- WebRTC 远程图传（可选）----
webrtc_server = None
if USE_WEBRTC:
    from maix import webrtc

    # 给摄像头挂一条 320x180 的 YVU420SP（即 NV12 的 Y 在前）子码流，
    # 专门喂给 WebRTC，避免把全分辨率帧重复编码一遍。
    stream_channel = cam.add_channel(320, 180, image.Format.FMT_YVU420SP)
    webrtc_server = webrtc.WebRTC()
    webrtc_server.bind_camera(stream_channel)
    webrtc_server.start()
    # 启动后打印访问地址，浏览器打开即可看实时画面。
    print("WebRTC:", webrtc_server.get_url())

# 启动横幅：分辨率 + 实际加载的模型路径，方便确认选对了模型。
print(
    "Hybrid detector v1.0: {}x{}, model={}".format(
        FRAME_WIDTH, FRAME_HEIGHT, model_path_for_device(sys.device_name())
    )
)

# ============================== 绘图配色 ==============================

panel_color = image.Color.from_rgb(0, 0, 0)            # 顶部信息栏的黑色底
projection_color = image.Color.from_rgb(255, 220, 0)   # 轴投影点的黄色十字

# 结果来源 → 检测框颜色，一眼看出当前是哪级策略在输出。
source_colors = {
    "Y": image.COLOR_GREEN,                    # 原图 YOLO（主路径）
    "T": image.Color.from_rgb(255, 220, 0),    # 模板跟踪（黄）
    "E": image.Color.from_rgb(0, 220, 255),    # 增强图 YOLO（青）
    "G": image.Color.from_rgb(255, 140, 0),    # 全画面模板重定位（橙）
}

print(
    "source legend: Y=green YOLO OK; T=yellow YOLO miss/template OK; "
    "E=cyan enhanced YOLO; G=orange global template"
)

# 记录上一帧循环起点，用于计算整帧耗时和 FPS。
last_loop_ms = time.ticks_ms()
fps_window_start_ms = last_loop_ms
fps_window_frames = 0
total_frames = 0
fps_window_detect_ms = 0.0
fps_window_sources = {"Y": 0, "T": 0, "E": 0, "G": 0, "-": 0}


# ============================== 主循环 ==============================
while not app.need_exit():
    # ---- 循环计时：本次循环距上次循环过了多少毫秒 ----
    loop_start_ms = time.ticks_ms()
    loop_cost_ms = loop_start_ms - last_loop_ms
    last_loop_ms = loop_start_ms
    fps_window_frames += 1
    total_frames += 1

    # ---- 读一帧原始图像 ----
    frame = cam.read()

    # 可选：镜头畸变矫正（广角镜头画面边缘会弯曲，矫正后更准）。
    if LENS_CORR_ENABLE:
        frame = frame.lens_corr(strength=LENS_CORR_STRENGTH)

    # ---- 混合检测/跟踪 ----
    # detect_cost_ms 只统计 tracker 内部耗时（含 NPU 推理），
    # 不含绘制和显示，方便观察算法本身的开销。
    detect_start_ms = time.ticks_ms()
    now_ms = time.ticks_ms()
    ball, debug = tracker.process(frame, now_ms)
    detect_cost_ms = time.ticks_ms() - detect_start_ms
    fps_window_detect_ms += max(0, detect_cost_ms)
    source_key = debug["source"]
    fps_window_sources[source_key] = fps_window_sources.get(source_key, 0) + 1

    # ---- 叠加静态可视化元素 ----
    draw_installation_axis(frame)                       # 青色标定轴
    frame.draw_rect(0, 0, FRAME_WIDTH, 34, panel_color, -1)  # 顶部黑色信息栏底

    if ball is not None:
        # ================== 检测到钢珠的分支 ==================

        # 1) 滤波：输入原始中心点，得到平滑后的坐标（同时内部更新速度）。
        filtered_x, filtered_y = position_filter.update(
            ball["cx"], ball["cy"], now_ms
        )

        # 2) 像素 → 厘米：把滤波后的坐标投影到标定轴并换算。
        # axis_ratio 是投影比例（0~1），_ 表示忽略垂直距离不接。
        position_cm, axis_ratio, _ = position_from_pixel(
            (filtered_x, filtered_y),
            AXIS_START_PX,
            AXIS_END_PX,
            AXIS_START_CM,
            AXIS_END_CM,
        )

        # 3) 把投影比例映射回像素坐标，画黄色十字表示"在轴上的位置"，
        #    方便直观确认换算是否正确（十字应贴着青色轴）。
        projected_x, projected_y = axis_point(
            axis_ratio, AXIS_START_PX, AXIS_END_PX
        )

        # 4) 按来源选框颜色（未知来源回退绿色）。
        source = ball["source"]
        box_color = source_colors.get(source, image.COLOR_GREEN)

        # 5) 画检测框：先把坐标夹紧到画面内，防止越界绘制出错。
        draw_x = max(0, int(ball["x"]))
        draw_y = max(0, int(ball["y"]))
        draw_w = max(1, min(FRAME_WIDTH - draw_x, int(ball["w"])))
        draw_h = max(1, min(FRAME_HEIGHT - draw_y, int(ball["h"])))
        frame.draw_rect(draw_x, draw_y, draw_w, draw_h, box_color, 2)

        # 滤波后的中心点十字（比框中心更平滑）。
        frame.draw_cross(
            int(round(filtered_x)), int(round(filtered_y)), box_color, 9, 2
        )

        # 轴上的投影点十字（黄色），指示换算位置。
        frame.draw_cross(
            int(round(projected_x)),
            int(round(projected_y)),
            projection_color,
            6,
            2,
        )

        # 6) 顶部主信息：厘米位置（带正负号）+ 来源字母。
        frame.draw_string(
            8,
            5,
            "BALL {:+.2f}cm {}".format(position_cm, source),
            color=image.COLOR_WHITE,
            scale=1.25,
            thickness=2,
        )

        # 7) 调试信息：贴在检测框下方。
        if DRAW_DEBUG:
            # Q = 质量分，Y = 原图候选框数，T = 局部模板相似度，
            # 末尾是本次检测耗时（毫秒）。
            debug_text = "{} Q{:.2f} Y{} T{:.2f} {}ms".format(
                source,
                ball["score"],
                debug["raw_objects"],
                debug["template_score"],
                detect_cost_ms,
            )
            # 文字 y 放在框下沿再往下 2px，但不能超出画面底部。
            text_y = min(FRAME_HEIGHT - 18, draw_y + draw_h + 2)
            frame.draw_string(
                # x 夹紧，保证文字起点在画面内且尽量对齐框左沿。
                max(0, min(draw_x, FRAME_WIDTH - 205)),
                text_y,
                debug_text,
                color=box_color,
                scale=0.8,
                thickness=1,
            )

        # 8) 组装并"发送"有效结果给主控。
        send_ball_result(
            True,
            position_cm,
            position_filter.vx,   # 滤波后的速度（像素/秒）
            ball["score"],        # 质量分 = 检测/匹配得分
            now_ms,
        )
    else:
        # ================== 未检测到钢珠的分支 ==================

        # 告知滤波器本帧缺失：超过 250ms 没有新测量就复位状态，
        # 防止下次锁定时用陈旧的速度外推。
        position_filter.mark_missing(now_ms)

        # 顶部显示红色 "BALL LOST"。
        frame.draw_string(
            8,
            5,
            "BALL LOST",
            color=image.COLOR_RED,
            scale=1.25,
            thickness=2,
        )

        # 丢失时的调试信息画在顶部信息栏下方（y=38）。
        if DRAW_DEBUG:
            # Y=原图框数，E=增强图框数，T=局部模板，G=全画面模板。
            debug_text = "Y{} E{} T{:.2f} G{:.2f} {}ms".format(
                debug["raw_objects"],
                debug["enhanced_objects"],
                debug["template_score"],
                debug["global_template_score"],
                detect_cost_ms,
            )
            frame.draw_string(
                8,
                38,
                debug_text,
                color=image.Color.from_rgb(255, 170, 0),
                scale=0.8,
                thickness=1,
            )

        # 发送无效结果帧（主控据此知道"当前无目标"）。
        send_ball_result(False, 0.0, 0.0, 0.0, now_ms)

    # ---- 可选：右上角显示 FPS ----
    if SHOW_FPS:
        # loop_cost_ms ≤ 0 时（时钟回拨等）直接记 0，避免除零。
        fps = 0 if loop_cost_ms <= 0 else int(1000 / loop_cost_ms)
        fps_text = "FPS:{}".format(fps)

        # 先量出文字宽度，右对齐（右边缘留 5px 边距）。
        text_width = image.string_size(
            fps_text, scale=1.0, thickness=1
        ).width()
        frame.draw_string(
            FRAME_WIDTH - text_width - 5,
            6,
            fps_text,
            color=image.COLOR_GREEN,
            scale=1.0,
            thickness=1,
        )

    # 每秒打印一次完整循环帧率和累计帧数。
    if PRINT_FPS:
        fps_window_elapsed_ms = loop_start_ms - fps_window_start_ms
        if fps_window_elapsed_ms >= FPS_PRINT_INTERVAL_MS:
            average_fps = (
                fps_window_frames * 1000.0 / fps_window_elapsed_ms
                if fps_window_elapsed_ms > 0
                else 0.0
            )
            average_detect_ms = (
                fps_window_detect_ms / fps_window_frames
                if fps_window_frames > 0
                else 0.0
            )
            print(
                "FPS {:.1f} total_frames={} window_frames={} "
                "detect_avg={:.1f}ms Y={} T={} E={} G={} lost={}".format(
                    average_fps,
                    total_frames,
                    fps_window_frames,
                    average_detect_ms,
                    fps_window_sources.get("Y", 0),
                    fps_window_sources.get("T", 0),
                    fps_window_sources.get("E", 0),
                    fps_window_sources.get("G", 0),
                    fps_window_sources.get("-", 0),
                )
            )
            fps_window_start_ms = loop_start_ms
            fps_window_frames = 0
            fps_window_detect_ms = 0.0
            fps_window_sources = {"Y": 0, "T": 0, "E": 0, "G": 0, "-": 0}

    # 受 DEBUG_LOG 开关控制的终端日志。
    debug_print(
        "source={} detect={}ms loop={}ms".format(
            debug["source"], detect_cost_ms, loop_cost_ms
        )
    )

    # 把画好标注的这一帧送到屏幕显示（WebRTC 走的是另一条子码流）。
    disp.show(frame)
