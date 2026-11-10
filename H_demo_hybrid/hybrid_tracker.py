"""适用于 MaixCAM 系列的 NPU + CPU 混合钢珠跟踪器。

正常情况下只运行 YOLO26。YOLO 瞬时丢失时，依次使用小窗口模板跟踪、
自适应亮度增强后的 YOLO，以及低频全画面归一化模板重定位。这里没有全图
Hough 圆搜索，也没有 FFT，因此更适合 MaixCAM 的 CPU 和 NPU 结构。

整体策略（按每帧的尝试顺序）：
    1. [Y] 原图 YOLO 检测           —— 主路径，最快最准；
    2. [T] 局部小窗口模板跟踪       —— YOLO 丢帧时的首选补救，开销极小；
    3. [E] 亮度归一化后再跑 YOLO    —— 画面过暗/过亮导致漏检时使用（低频）；
    4. [G] 全画面模板重定位         —— 目标短暂离开视野又回来时兜底（低频）；
    5. 超过 reset_ms 彻底放弃，清空状态重新寻找。
"""

import math

import cv2
import numpy as np

# 模块边界：
#   - 输入是一张 MaixCAM 帧和单调递增的毫秒时间戳；
#   - 输出是统一结果字典或 None，并附带只读调试统计；
#   - 类内部保存跟踪历史，但不负责相机、显示、串口和厘米换算。
# OpenCV 与 numpy 只在需要 CPU 图像处理时使用，NPU 推理仍由
# 传入的 MaixPy detector 完成。修改阈值前应保留各来源的对比测试。


def clamp(value, minimum=0.0, maximum=1.0):
    """把数值夹紧到 [minimum, maximum] 区间（越界时取边界值）。

    用于归一化打分：保证各项得分始终落在 0~1 之间，
    方便后续加权求和时各分量量纲一致。
    """
    return max(minimum, min(maximum, value))


class HybridBallTracker:
    """融合 YOLO、亮度归一化、模板跟踪和快速经典候选。

    职责：每帧输入一张原始图像，输出统一格式的钢珠结果字典
    （含 x/y/w/h、中心点 cx/cy、得分 score、来源 source），
    或者返回 None 表示本帧确实找不到目标。

    内部维护的状态：
        - 上一帧结果 last_result / last_seen_ms：用于时序门控和速度预测；
        - 速度 velocity_x / velocity_y：像素/秒，用于外推下一帧位置；
        - 模板 template：最近一次成功检测时截取的灰度小图，
          以及钢珠在模板内的偏移 template_ball_offset。
    """
    # 状态机的简化视图：
    #   未锁定 --Y>=acquire_confidence--> 已锁定
    #   已锁定 --Y--> 正常跟踪
    #   已锁定 --Y失败--> T -> E -> G（按各自频率尝试）
    #   已锁定 --超过 reset_ms--> 清空状态并回到未锁定
    # result["source"] 记录本帧最终采用的路径，debug 中则保留各路径
    # 的中间统计，便于区分“没有候选”和“有候选但没通过门槛”。

    def __init__(self, detector, width, height):
        """初始化跟踪器。

        参数:
            detector: MaixCAM 的 nn.YOLO26 模型实例（负责真正的 NPU 推理）。
            width:    输入帧宽度（像素），即模型输入宽。
            height:   输入帧高度（像素），即模型输入高。
        """
        # detector、width、height 在实例生命周期内视为只读依赖。
        # width/height 必须与 detector.detect() 接收的帧尺寸一致，
        # 否则搜索窗口、边界夹紧和模板裁剪都会使用错误坐标。
        self.detector = detector
        self.width = width
        self.height = height

        # 缩放系数：YOLO 模型按 640 宽训练，这里把"按 640 宽设计的
        # 经验阈值"（如搜索半径 48px）按实际分辨率等比换算。
        self.scale = width / 640.0

        # ---------------- YOLO 置信度与 NMS 阈值 ----------------
        # YOLO 使用较低门限获取候选，再用时序位置和尺寸选择最佳目标。
        self.raw_confidence = 0.18       # 原图检测的低门限：宁可多检，交给 _select_yolo 挑
        self.enhanced_confidence = 0.15  # 增强图检测的门限（更宽松，因为图像被改过）
        self.acquire_confidence = 0.28   # 冷启动"锁定目标"的最低分（此前没有跟踪状态）
        self.iou_threshold = 0.45        # NMS 非极大值抑制的 IoU 阈值，去重叠框

        # ---------------- 各补救策略的运行频率与判定阈值 ----------------
        # 低成本补救策略的运行频率。正常检测成功时不会执行它们。
        # 频率以"连续丢帧数 missing_frames"取模来控制：
        # interval=1 表示每帧执行，interval=N 表示约每 N 个丢失帧
        # 执行一次；具体相位由 process() 中的取模表达式决定。
        self.enhanced_retry_interval = 2     # 每丢 2 帧做 1 次亮度增强复检
        self.global_template_interval = 3    # 每丢 3 帧做 1 次全画面模板搜索
        self.template_refresh_interval = 5   # 正常跟踪时每 5 帧刷新一次模板
        self.template_threshold = 0.48       # 局部模板匹配的最低相似度（0~1）
        self.global_template_threshold = 0.60  # 全画面模板匹配要求更严（0~1）
        self.reset_ms = 900  # 丢失超过 0.9 秒则彻底放弃，清空全部跟踪状态

        # ---------------- CLAHE 局部对比度增强器 ----------------
        # 用于两种场景：1) 亮度归一化（拉回训练亮度范围）；
        # 2) 全画面模板匹配后的纹理校验（排除黑管帽误匹配）。
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
        # 模板校验用更细的分块（4x4），让小块内的对比度提升更局部。
        self.template_clahe = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(4, 4)
        )

        # ---------------- 逐帧运行状态 ----------------
        # 这些字段由 _commit() 或超时路径统一维护；调用方不应直接改写。
        # 时间单位固定为毫秒，速度单位固定为像素/秒，坐标单位为像素。
        self.frame_index = 0        # 已处理的帧计数（用于取模控制刷新频率）
        self.missing_frames = 0     # 连续丢失帧数（成功一次即清零）
        self.last_result = None     # 最近一次成功结果字典（None = 尚未锁定目标）
        self.last_seen_ms = None    # 最近一次成功的时间戳（毫秒）
        self.velocity_x = 0.0       # 目标速度 x 分量（像素/秒），用于位置预测
        self.velocity_y = 0.0       # 目标速度 y 分量（像素/秒）

        # 模板跟踪所需的两张"底牌"：
        self.template = None              # 灰度模板图（numpy 数组）
        self.template_ball_offset = None  # (dx, dy, w, h)：钢珠框相对模板左上角的偏移和尺寸

    @staticmethod
    def _object_to_result(obj, source):
        """把 MaixCAM 检测对象统一转换成本类内部的结果字典。

        参数:
            obj:    detector.detect() 返回的检测对象（含 x/y/w/h/score/class_id）。
            source: 标记结果来源的字符串（"Y"/"E" 等），随结果一起透传。

        返回:
            统一字典：
            - x, y, w, h: 框的左上角坐标和宽高（int）；
            - cx, cy:     框中心点坐标（float，便于做速度计算）；
            - score:      检测置信度；
            - source:     来源标记；
            - class_id:   类别编号。
        """
        # 此处做一次显式复制，避免把 detector 返回对象的可变引用
        # 保存进跟踪状态。x/y/w/h 保留整数用于绘制，cx/cy 保留
        # 浮点数用于预测，以免连续帧的半像素误差被累积成速度偏差。
        return {
            "x": int(obj.x),
            "y": int(obj.y),
            "w": int(obj.w),
            "h": int(obj.h),
            # 中心点 = 左上角 + 半个宽高；用 float 保留精度，
            # 因为速度预测和模板匹配都基于中心点。
            "cx": float(obj.x + obj.w * 0.5),
            "cy": float(obj.y + obj.h * 0.5),
            "score": float(obj.score),
            "source": source,
            "class_id": int(obj.class_id),
        }

    def _select_yolo(self, objects, now_ms, source):
        """从 YOLO 输出的多个候选框中，结合时序信息挑出最可能是钢珠的那个。

        为什么要挑选而不是直接取最高分：低门限（0.15~0.18）会产生
        很多误检框，单看置信度容易跟丢或跳到别的物体上。
        这里用"置信度 + 位置合理性 + 尺寸一致性"三项加权打分。

        参数:
            objects:   detector.detect() 返回的检测列表。
            now_ms:    当前时间戳（毫秒）。
            source:    结果来源标记（"Y" 原图 / "E" 增强图）。

        返回:
            最佳结果字典；没有合格候选时返回 None。
        """
        # 该方法只选择候选，不写入 self.last_result 或速度状态；
        # 只有 process() 判定成功后调用 _commit()，才允许推进状态。
        # 因此这里失败不会留下“半更新”的跟踪历史。
        if not objects:
            return None

        # 第一步：全部转成统一字典格式。
        # YOLO 原始对象和模板匹配结果必须走同一字段契约，
        # 后续位置、尺寸和速度逻辑才能共享。
        candidates = [self._object_to_result(obj, source) for obj in objects]

        # --- 冷启动分支：还没有跟踪历史 ---
        # 此时无法用位置/尺寸做先验，只能取置信度最高的框，
        # 且必须达到 acquire_confidence 才算"锁定目标"，
        # 避免一开局就被一个低分误检带偏。
        if self.last_result is None or self.last_seen_ms is None:
            best = max(candidates, key=lambda item: item["score"])
            return best if best["score"] >= self.acquire_confidence else None

        # --- 热跟踪分支：有历史状态，做时序一致性打分 ---

        # dt：距上次成功检测的时间（秒），夹在 [0, 0.12]：
        # 上限 0.12s 防止丢帧过久后外推距离过远（那样门控就失去意义）。
        dt = clamp((now_ms - self.last_seen_ms) * 0.001, 0.0, 0.12)

        # 用上一帧速度外推"现在应该在哪"。
        predicted_x = self.last_result["cx"] + self.velocity_x * dt
        predicted_y = self.last_result["cy"] + self.velocity_y * dt

        # 上一帧目标的平均边长（宽高各半），作为尺寸比较基准。
        previous_size = max(1.0, 0.5 * (self.last_result["w"] + self.last_result["h"]))

        # 位置门控半径：候选中心离预测位置超过这个距离就几乎不加分。
        # 取"48px 换算值"和"上一尺寸的 4.5 倍"中的较大者——
        # 目标越大，允许的活动范围越大。
        position_gate = max(48.0 * self.scale, previous_size * 4.5)

        # 遍历候选，计算综合得分，取分最高者。
        best = None
        best_value = -1.0
        for candidate in candidates:
            # 1) 位置得分：离预测位置越近得分越高，门控外为 0。
            distance = math.hypot(
                candidate["cx"] - predicted_x,
                candidate["cy"] - predicted_y,
            )
            position_score = clamp(1.0 - distance / position_gate)

            # 2) 尺寸得分：与上一帧尺寸差得越多得分越低。
            #    容差 0.75 表示尺寸相差 75% 时得分为 0。
            candidate_size = max(1.0, 0.5 * (candidate["w"] + candidate["h"]))
            size_error = abs(candidate_size - previous_size) / previous_size
            size_score = clamp(1.0 - size_error / 0.75)

            # 3) 综合 = 置信度 + 0.30 * 位置 + 0.10 * 尺寸。
            #    置信度权重最高，位置次之（防跳变），尺寸权重最低（防误检）。
            value = candidate["score"] + 0.30 * position_score + 0.10 * size_score
            if value > best_value:
                best_value = value
                best = candidate

        if best is None:
            return None

        # 最后一道防线：低置信度框只有在上一位置附近才接受；
        # 高置信度框允许全画面重定位。
        # 也就是说：分数 < 0.38 的框必须贴近预测位置才收，
        # 而 ≥ 0.38 的强检测即使出现在远处也认可（允许目标瞬移/大幅运动）。
        distance = math.hypot(best["cx"] - predicted_x, best["cy"] - predicted_y)
        if distance > position_gate and best["score"] < 0.38:
            return None
        return best

    @staticmethod
    def _frame_to_rgb_and_gray(frame):
        """把 MaixCAM 帧对象转成 (RGB 彩图, 灰度图) 两个 numpy 数组。

        延迟导入使本模块可在电脑上单独测试经典候选部分——
        模块顶层不依赖 maix 库，只有真正跑设备时才需要。
        """
        # image2cv(copy=False) 返回的是借用缓冲；调用方只能在当前
        # frame 仍有效且未被下一帧覆盖时使用 rgb/gray。本方法返回的
        # gray 由 cvtColor 新建，但 rgb 仍可能引用原帧内存。
        from maix import image as maix_image

        # image2cv：MaixCAM 帧 -> OpenCV 数组。
        # ensure_braw=False：保持原始 RGB 顺序（不是 BGR）；
        # copy=False：零拷贝，直接引用底层缓冲，省一次内存复制。
        rgb = maix_image.image2cv(frame, ensure_bgr=False, copy=False)

        # 彩图转灰度：模板匹配只需要单通道亮度信息。
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return rgb, gray

    def _update_template(self, gray, result):
        """用一次成功的检测结果截取模板图（供后续帧做模板匹配）。

        截取策略：在钢珠框四周留 12% 的边距（pad），
        让模板包含一点背景，匹配时更稳定；同时记录钢珠框
        在模板内的相对偏移，匹配成功后能反算回钢珠的全图坐标。

        参数:
            gray:   当前帧灰度图。
            result: 成功检测的结果字典（含 x/y/w/h）。
        """
        # 模板包含背景边缘的意图是提高区分度；template_ball_offset
        # 保存“模板坐标 -> 钢珠框坐标”的固定变换。刷新模板时两者
        # 必须成对更新，绝不能复用旧模板配新偏移。
        # 模板尺寸下限 8px：太小的模板匹配结果不可靠。
        box_width = max(8, int(result["w"]))
        box_height = max(8, int(result["h"]))

        # 四周留白（至少 2px），框越宽留白越多（12%）。
        pad_x = max(2, int(round(box_width * 0.12)))
        pad_y = max(2, int(round(box_height * 0.12)))

        # 计算模板在全图中的裁剪范围，并夹紧到图像边界内
        # （钢珠贴近画面边缘时，pad 可能越界）。
        x0 = max(0, int(result["x"]) - pad_x)
        y0 = max(0, int(result["y"]) - pad_y)
        x1 = min(self.width, int(result["x"] + result["w"]) + pad_x)
        y1 = min(self.height, int(result["y"] + result["h"]) + pad_y)

        # 裁剪区域太小（<8px）说明钢珠快出画了，放弃更新，
        # 保留上一份还可用的模板。
        if x1 - x0 < 8 or y1 - y0 < 8:
            return

        # .copy()：必须复制出独立数据，避免模板直接引用摄像头
        # 的帧缓冲（下一帧读入时会覆盖模板内容）。
        template = gray[y0:y1, x0:x1].copy()

        # 标准差太小（<5）说明这块区域几乎是纯色（过曝/过暗），
        # 没有纹理可供匹配，更新了反而有害，直接丢弃。
        if float(np.std(template)) < 5.0:
            return

        # 保存模板 + 钢珠框相对模板左上角的偏移量和尺寸，
        # 匹配成功时：全图钢珠坐标 = 匹配左上角坐标 + 这里的偏移。
        self.template = template
        self.template_ball_offset = (
            int(result["x"] - x0),
            int(result["y"] - y0),
            int(result["w"]),
            int(result["h"]),
        )

    def _track_template(self, gray, now_ms, full_frame=False):
        """用模板匹配在（局部或全画面）灰度图中寻找钢珠。

        参数:
            gray:       当前帧灰度图。
            now_ms:     当前时间戳（毫秒）。
            full_frame: False = 只在预测位置附近的局部窗口搜（默认，快）；
                        True  = 整幅画面搜（慢，用于彻底重定位）。

        返回:
            (result, score)
            - result: 成功时为结果字典，失败时为 None；
            - score:  本次匹配得到的最高相似度（0~1），供调试显示。
        """
        # 局部搜索近似 O(search_area * template_area)，全图搜索成本
        # 显著更高，所以 process() 只低频调用 full_frame=True。
        # 坐标换算顺序固定为：搜索子图位置 -> 加搜索窗口原点 ->
        # 加模板内钢珠偏移 -> 得到全图框坐标。
        # 前置条件：模板、历史状态缺一不可，否则无从匹配。
        if (
            self.template is None
            or self.template_ball_offset is None
            or self.last_result is None
            or self.last_seen_ms is None
        ):
            return None, 0.0

        # dt 同 _select_yolo，夹在 [0, 0.15]，用于位置预测。
        dt = clamp((now_ms - self.last_seen_ms) * 0.001, 0.0, 0.15)
        predicted_x = self.last_result["cx"] + self.velocity_x * dt
        predicted_y = self.last_result["cy"] + self.velocity_y * dt

        # 速度余量：目标运动越快，预测越不可靠，搜索窗口要相应放大。
        speed_margin = math.hypot(self.velocity_x, self.velocity_y) * dt

        template_h, template_w = self.template.shape[:2]

        if full_frame:
            # --- 全画面模式：搜索整张图，门槛更高，来源标记 "G" ---
            x0, y0, x1, y1 = 0, 0, self.width, self.height
            required_score = self.global_template_threshold  # 0.60，更严格
            result_source = "G"
        else:
            # --- 局部模式：围绕预测位置开一个矩形窗口 ---
            # 窗口半径 = max(34px 换算值, 上一帧框宽的 2.5 倍) + 速度余量，
            # 再以画面宽度的 22% 封顶（避免窗口过大退化成全图搜索）。
            search_radius = int(
                min(
                    self.width * 0.22,
                    max(34.0 * self.scale, self.last_result["w"] * 2.5)
                    + speed_margin,
                )
            )
            # 窗口 = 预测中心 ± (搜索半径 + 模板半宽/半高)，再夹紧到画面内。
            x0 = max(
                0, int(round(predicted_x - search_radius - template_w * 0.5))
            )
            y0 = max(
                0, int(round(predicted_y - search_radius - template_h * 0.5))
            )
            x1 = min(
                self.width,
                int(round(predicted_x + search_radius + template_w * 0.5)),
            )
            y1 = min(
                self.height,
                int(round(predicted_y + search_radius + template_h * 0.5)),
            )
            required_score = self.template_threshold  # 0.48
            result_source = "T"

        # 裁出待搜索区域。注意 matchTemplate 要求搜索图必须 ≥ 模板，
        # 否则（例如预测位置贴近画面边缘）直接判失败。
        search = gray[y0:y1, x0:x1]
        if search.shape[0] < template_h or search.shape[1] < template_w:
            return None, 0.0

        # 归一化互相关匹配（TM_CCOEFF_NORMED）：结果范围约 [-1, 1]，
        # 越接近 1 表示与模板越相似。对亮度线性变化不敏感。
        response = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)

        # 取响应图中的最大值及其位置（左上角坐标）。
        _, max_value, _, max_location = cv2.minMaxLoc(response)
        if max_value < required_score:
            # 最高分仍不达标 → 认为没找到，返回分数供调试观察。
            return None, float(max_value)

        # 把匹配位置从"搜索子图坐标"换算回"全图坐标"。
        match_x = x0 + max_location[0]
        match_y = y0 + max_location[1]

        # 模板左上角 + 模板内偏移 = 钢珠框的全图坐标。
        offset_x, offset_y, ball_w, ball_h = self.template_ball_offset
        ball_x = match_x + offset_x
        ball_y = match_y + offset_y

        # 构造与 YOLO 一致的结果字典。
        # x/y/w/h 复用保存模板时记录的钢珠尺寸，不对匹配框重新估计
        # 尺度；该实现没有多尺度搜索，因此模板本身不能长期代表目标
        # 距离或尺寸发生明显变化后的外观。
        # score 映射到 [0.30, 0.95]：模板匹配的分不等于检测置信度，
        # 不能直接当 0~1 的检测分用，做一下保守的线性映射。
        result = {
            "x": int(ball_x),
            "y": int(ball_y),
            "w": int(ball_w),
            "h": int(ball_h),
            "cx": float(ball_x + ball_w * 0.5),
            "cy": float(ball_y + ball_h * 0.5),
            "score": float(clamp(0.30 + 0.65 * max_value)),
            "source": result_source,
            "class_id": 0,
        }

        # 全画面模式误匹配风险高（画面里可能有长得像钢珠的东西），
        # 命中后还要过一道纹理校验，不合格视为误匹配。
        if full_frame and not self._verify_global_template(gray, result):
            return None, float(max_value)
        return result, float(max_value)

    def _verify_global_template(self, gray, result):
        """用相对纹理排除与钢珠模板相似的黑色水管端帽。

        背景：钢珠是深色圆形，画面里的黑色圆管口（端帽）在
        模板匹配时也很容易得高分。区别在于——钢珠表面有高光、
        有背景反射的纹理，而管口内部近乎纯黑、没有纹理。
        本函数在候选区域中心的圆形范围内检查 CLAHE 增强后的
        纹理强度（标准差）和动态范围（P90-P10 差值），
        太"平"的就判定为误匹配。

        参数:
            gray:   当前帧灰度图。
            result: 全画面模板匹配得到的候选结果。

        返回:
            True = 通过纹理校验（可信）；False = 判定误匹配。
        """
        # 51.0 和 138.0 是针对当前场景/图像格式使用的经验门槛，
        # 不是设备无关的物理常数。调整它们时应同时统计钢珠真阳性、
        # 黑色管口误匹配和不同曝光条件，而不能只看单个样例。
        # 裁出候选区域，并夹紧到画面内。
        x0 = max(0, int(result["x"]))
        y0 = max(0, int(result["y"]))
        x1 = min(self.width, x0 + int(result["w"]))
        y1 = min(self.height, y0 + int(result["h"]))
        patch = gray[y0:y1, x0:x1]

        # 区域太小没法做统计，保守判否。
        if patch.shape[0] < 8 or patch.shape[1] < 8:
            return False

        # CLAHE 增强后再统计：消除整体亮度的影响，
        # 只看"局部明暗起伏"这一相对特征。
        enhanced = self.template_clahe.apply(patch)
        patch_h, patch_w = enhanced.shape[:2]

        # 用 ogrid 生成像素坐标网格，构造中心圆形掩膜
        # （半径 = 区域短边的 75%，即只看中心，避开边缘背景）。
        yy, xx = np.ogrid[:patch_h, :patch_w]
        radius = min(patch_w, patch_h) * 0.5
        inner_mask = (
            (xx - patch_w * 0.5) ** 2 + (yy - patch_h * 0.5) ** 2
            <= (radius * 0.75) ** 2
        )

        # 圆内像素太少（区域太小）→ 统计不可靠，判否。
        if np.count_nonzero(inner_mask) < 20:
            return False

        # 只取圆内像素做两项统计。
        inner = enhanced[inner_mask]

        # 1) 纹理强度：像素标准差。纯黑管口 ≈ 0，钢珠高光区明显更大。
        texture = float(np.std(inner))

        # 2) 动态范围：90 分位 - 10 分位。排除个别噪点后
        #    的明暗跨度，纯色区域该值接近 0。
        dynamic_range = float(
            np.percentile(inner, 90) - np.percentile(inner, 10)
        )

        # 双阈值都过才算真目标。
        # 使用 CLAHE 后的相对纹理，不依赖原始画面的绝对亮度。
        return texture >= 51.0 and dynamic_range >= 138.0

    def _normalize_rgb(self, rgb, gray):
        """把过暗、过亮或局部不均匀画面拉回训练数据常见范围。

        YOLO 模型是在正常亮度的数据上训练的，画面太暗/太亮时
        检测率会骤降。本函数先看整体灰度均值：
          - 均值异常（<95 或 >170）→ 用 gamma 校正把均值拉回 ~125；
          - 均值正常 → 只做 CLAHE 局部对比度增强，改善光照不均。

        参数:
            rgb:   原始 RGB 彩图。
            gray:  对应灰度图（用于计算均值）。

        返回:
            (corrected_rgb, mean_level)
            - corrected_rgb: 校正后的 RGB 图；
            - mean_level:    校正前的灰度均值（调试用）。
        """
        # 输入 rgb 应为 RGB 顺序，输出也保持 RGB，避免送入 detector
        # 时发生红蓝通道交换。gamma LUT 作用于三个通道，CLAHE 分支
        # 只增强 LAB 的 L 通道，因此颜色信息不会被主动重新着色。
        # 灰度均值代表画面整体亮度。
        mean_level = float(cv2.mean(gray)[0])

        # --- 分支一：整体过暗或过亮 → gamma 校正 ---
        if mean_level < 95.0 or mean_level > 170.0:
            # 把均值夹到 [8, 247] 再归一化到 0~1，
            # 防止 log(0) 或 log(1) 导致数学错误。
            safe_mean = max(8.0, min(247.0, mean_level)) / 255.0
            target = 125.0 / 255.0  # 目标亮度（训练数据的典型均值附近）

            # 求 gamma：使 safe_mean^gamma == target
            #   → gamma = ln(target) / ln(safe_mean)
            # 过暗时 gamma < 1（提亮），过亮时 gamma > 1（压暗）。
            gamma = math.log(target) / math.log(safe_mean)

            # 夹紧 gamma 到 [0.55, 1.75]，避免极端画面把图改得面目全非。
            gamma = clamp(gamma, 0.55, 1.75)

            # 预先算好 256 级映射表（查找表 LUT），一次算完整帧查表，
            # 比逐像素做幂运算快得多（嵌入式 CPU 上很关键）。
            lut = np.array(
                [
                    int(round(255.0 * ((index / 255.0) ** gamma)))
                    for index in range(256)
                ],
                dtype=np.uint8,
            )
            return cv2.LUT(rgb, lut), mean_level

        # --- 分支二：亮度正常 → 只做 CLAHE 局部对比度增强 ---
        # 转到 LAB 色彩空间：L = 亮度通道，AB = 颜色通道。
        # 只增强 L 通道可以提升对比度而不偏色。
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), mean_level

    def _detect_enhanced(self, rgb, gray, now_ms):
        """亮度归一化后再跑一次 YOLO（"E" 来源的检测）。

        流程：归一化 → 转回 MaixCAM 图像对象 → detect → _select_yolo 挑选。

        返回:
            (result, object_count, mean_level)
            - result:       选中的结果或 None；
            - object_count: 本次原始候选框数量（调试显示用）；
            - mean_level:   校正前亮度均值（调试显示用）。
        """
        # 这是补救路径而不是每帧主路径：它需要颜色转换、CLAHE/gamma、
        # 再次 NPU 推理，开销明显高于原图 YOLO。调用频率由
        # enhanced_retry_interval 控制，防止正常丢失帧中反复增强。
        from maix import image as maix_image

        # 第一步：亮度/对比度校正。
        corrected_rgb, mean_level = self._normalize_rgb(rgb, gray)

        # 第二步：numpy RGB 数组转回 MaixCAM 的图像对象再送 NPU。
        # bgr=False：说明数组是 RGB 顺序；copy=False：零拷贝。
        corrected_image = maix_image.cv2image(
            corrected_rgb, bgr=False, copy=False
        )

        # 第三步：推理。enhanced_confidence 比原图更宽松，
        # 因为校正后的图像分布与训练数据仍可能有差异。
        objects = self.detector.detect(
            corrected_image,
            conf_th=self.enhanced_confidence,
            iou_th=self.iou_threshold,
        )

        # 第四步：同样经过时序一致性筛选，来源标记 "E"。
        return self._select_yolo(objects, now_ms, "E"), len(objects), mean_level

    def _commit(self, result, now_ms, gray=None, refresh_template=False):
        """把一次成功结果写入跟踪状态（所有成功路径的共同出口）。

        做三件事：
        1. 用相邻两次成功的位移估算速度（带指数平滑）；
        2. 记录结果与时间戳，丢失计数清零；
        3. 按需更新模板。

        参数:
            result:            本次成功的结果字典。
            now_ms:            当前时间戳。
            gray:              灰度图；仅在需要更新模板时传入（可为 None）。
            refresh_template:  是否强制刷新模板。
        """
        # 这是跟踪状态的唯一成功出口：所有 Y/T/E/G 路径都必须经过
        # 本方法，才能更新 last_result、last_seen_ms、速度和模板。
        # 不在这里返回 result，结果字典的内容由产生它的路径负责正确。
        # --- 速度估计（一阶指数平滑） ---
        if self.last_result is not None and self.last_seen_ms is not None:
            # dt 下限 0.005s 防止除零/除极小数导致速度爆炸；
            # 上限 0.12s 防止长时间间隔算出的速度污染状态。
            dt = clamp((now_ms - self.last_seen_ms) * 0.001, 0.005, 0.12)

            # 本帧实测速度 = 位移 / 时间。
            measured_vx = (result["cx"] - self.last_result["cx"]) / dt
            measured_vy = (result["cy"] - self.last_result["cy"]) / dt

            # 平滑：旧速度占 65%，新测量占 35%。
            # 既快速响应真实机动，又不至于被单帧抖动带偏。
            self.velocity_x = 0.65 * self.velocity_x + 0.35 * measured_vx
            self.velocity_y = 0.65 * self.velocity_y + 0.35 * measured_vy
        else:
            # 第一次锁定目标，没有可参考的速度，置零。
            self.velocity_x = 0.0
            self.velocity_y = 0.0

        # --- 记录状态：结果、时间戳，丢失计数清零 ---
        self.last_result = result
        self.last_seen_ms = now_ms
        self.missing_frames = 0

        # --- 模板维护 ---
        # 两种情况需要刷新模板：调用方强制要求（如增强检测成功后，
        # 原模板可能已过期），或当前根本没有模板（冷启动）。
        if gray is not None and (refresh_template or self.template is None):
            self._update_template(gray, result)

    def process(self, frame, now_ms):
        """处理一帧的主入口（每帧只调用一次）。

        按优先级依次尝试：原图 YOLO → 局部模板 → 增强图 YOLO → 全画面模板。
        一旦某级成功立即返回；全部失败则返回 (None, debug)。

        参数:
            frame:  MaixCAM 摄像头帧对象。
            now_ms: 当前时间戳（毫秒）。

        返回:
            (result, debug)
            - result: 成功时为结果字典，失败时为 None；
            - debug:  调试统计字典，字段含义：
                raw_objects       本帧原图 YOLO 候选框数
                enhanced_objects  增强图 YOLO 候选框数
                template_score    局部模板匹配的最高相似度
                global_template_score 全画面模板匹配的最高相似度
                brightness        校正前灰度均值（-1 表示未做增强）
                source            本次结果来源（"Y"/"T"/"E"/"G"/"-"）
        """
        # 每帧采用“先便宜、后昂贵；先局部、后全局”的短路策略：
        # 任一级成功后立即返回，不继续运行后续补救，以控制最坏耗时。
        # 未锁定时仍然会执行 YOLO，但模板/增强/全局路径只有在存在
        # 足够历史状态时才可能真正找到目标。
        # debug 是观测数据，不参与结果判定；不要依赖它做控制决策。
        self.frame_index += 1

        # 调试统计的初始值。
        debug = {
            "raw_objects": 0,
            "enhanced_objects": 0,
            "template_score": 0.0,
            "global_template_score": 0.0,
            "brightness": -1.0,
            "source": "-",
        }

        # ================= 第一级：原图 YOLO（主路径） =================
        # 该检测每帧必做，保证正常光照下始终有当前帧的语义检测结果。
        # 低门限多检，交给 _select_yolo 用时序信息挑最佳框。
        objects = self.detector.detect(
            frame,
            conf_th=self.raw_confidence,
            iou_th=self.iou_threshold,
        )
        debug["raw_objects"] = len(objects)
        result = self._select_yolo(objects, now_ms, "Y")

        if result is not None:
            # 检测成功：决定是否刷新模板。
            # 无模板（冷启动）或每 template_refresh_interval 帧刷新一次，
            # 让模板跟上目标外观/背景的变化。
            refresh = (
                self.template is None
                or self.frame_index % self.template_refresh_interval == 0
            )
            gray = None
            if refresh:
                # 转灰度图只为模板服务；正常帧不做这步以省 CPU。
                _, gray = self._frame_to_rgb_and_gray(frame)
            self._commit(result, now_ms, gray, refresh_template=refresh)
            debug["source"] = "Y"
            return result, debug

        # ================= 以下都是 YOLO 没检到的补救路径 =================
        # 累加连续丢失帧数（_commit 成功时会清零）。
        self.missing_frames += 1

        # 后续补救都需要灰度图，这里统一转换一次（rgb 供增强检测复用）。
        rgb, gray = self._frame_to_rgb_and_gray(frame)

        # ---------- 第二级：局部模板跟踪（最便宜的补救） ----------
        # 即使 missing_frames=1 也会尝试，优先用连续外观信息补一帧，
        # 不让短暂的 YOLO 漏检直接进入更昂贵的增强检测。
        # 只在预测位置附近的小窗口里搜，开销小，几乎每帧都做。
        result, template_score = self._track_template(gray, now_ms)
        debug["template_score"] = template_score
        if result is not None:
            # 模板跟踪成功：不传 gray → 不刷新模板
            # （跟踪结果置信度不如检测，不宜用来污染模板）。
            self._commit(result, now_ms)
            debug["source"] = "T"
            return result, debug

        # ---------- 第三级：亮度增强后重跑 YOLO（低频） ----------
        # missing_frames % interval == 1 表示：丢帧后的第 1、3、5…帧执行，
        # 即每丢 2 帧做一次（interval=2），控制增强检测的开销。
        if self.missing_frames % self.enhanced_retry_interval == 1:
            result, object_count, brightness = self._detect_enhanced(
                rgb, gray, now_ms
            )
            debug["enhanced_objects"] = object_count
            debug["brightness"] = brightness
            if result is not None:
                # 增强检测成功说明画面确实异常，此时值得用它
                # 强制刷新一次模板（refresh_template=True）。
                self._commit(result, now_ms, gray, refresh_template=True)
                debug["source"] = "E"
                return result, debug

        # ---------- 第四级：全画面模板重定位（低频兜底） ----------
        # 全图搜索只找“旧模板”，不搜索所有圆形目标；若目标外观已
        # 明显变化，它可能失败并最终触发 reset，而不是错误地重新锁定。
        # 每丢 3 帧做一次。用于目标短暂离开局部窗口、
        # 但还没走远的场景（例如快速滚动又回来）。
        if (
            self.template is not None
            and self.missing_frames % self.global_template_interval == 0
        ):
            result, global_score = self._track_template(
                gray, now_ms, full_frame=True
            )
            debug["global_template_score"] = global_score
            if result is not None:
                self._commit(result, now_ms)
                debug["source"] = "G"
                return result, debug

        # ---------- 超时重置：彻底放弃本次跟踪 ----------
        # 连续 missing_frames 全部落空且距上次成功已超过 reset_ms
        # （0.9 秒），清空历史状态和模板——下次冷启动重新锁定，
        # 避免用过期的速度/模板一直追一个可能已不在的目标。
        if self.last_seen_ms is not None and now_ms - self.last_seen_ms >= self.reset_ms:
            self.last_result = None
            self.last_seen_ms = None
            self.velocity_x = 0.0
            self.velocity_y = 0.0
            self.template = None
            self.template_ball_offset = None

        # 四级全部失败：本帧判定为"丢失"。
        # 返回 None 不代表调用方必须停止系统；主循环仍应发送无效帧、
        # 更新滤波器缺失状态并继续取下一帧。
        return None, debug
