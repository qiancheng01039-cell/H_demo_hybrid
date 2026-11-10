"""钢珠像素位置换算和低延时 alpha-beta 滤波。

本模块负责两件事：
1. 把相机画面上的像素坐标，沿一条"标定轴"换算成物理世界里的厘米位置；
2. 用自适应 alpha-beta 滤波器对连续帧的测量结果做平滑，
   在抑制抖动的同时尽量不引入额外延迟（对实时控制很重要）。
"""

import math

# 坐标与单位约定：
#   - 像素坐标使用相机图像坐标系，x 向右、y 向下，原点在左上角；
#   - 标定轴允许任意方向，本项目主程序使用水平轴；
#   - position_cm 的单位由调用方标定值决定，当前主程序固定为厘米；
#   - 滤波速度单位为像素/秒，不与厘米/秒混用。
# 本模块没有 I/O，也没有全局可变状态；相同输入总是得到相同输出。


def project_onto_axis(point, axis_start, axis_end):
    """把一个像素点垂直投影到标定轴上。

    参数:
        point:        待投影的像素点 (px, py)。
        axis_start:   标定轴起点像素坐标 (x0, y0)。
        axis_end:     标定轴终点像素坐标 (x1, y1)。

    返回:
        (ratio, distance)
        - ratio:     投影点在轴上的相对位置。0.0 表示正好在起点，
                     1.0 表示正好在终点，0~1 之间表示在两点之间，
                     超出 [0, 1] 说明投影点落在轴的延长线上。
        - distance:  原始点到投影点的垂直距离（像素）。
                     该值越大，说明目标离标定轴越"偏"。

    异常:
        ValueError: 两个标定端点重合，无法构成一条轴。
    """
    # 核心公式使用点积投影。ratio 不做截断是有意设计：
    #   ratio<0 或 ratio>1 能如实表达目标落在标定轴延长线方向，
    #   调用方可以根据应用场景决定是否拒绝、限幅或仅提示安装偏移。
    # distance 同样不参与拒绝判断，本函数只负责几何计算。
    px, py = point
    x0, y0 = axis_start
    x1, y1 = axis_end

    # 轴的方向向量 (dx, dy) 及其长度平方。
    # 用长度平方而不是长度，可以避免一次开方运算。
    dx = x1 - x0
    dy = y1 - y0
    length_squared = dx * dx + dy * dy
    if length_squared <= 0:
        # 起点和终点重合（或距离极近），标定无效。
        raise ValueError("calibration endpoints must be different")

    # 向量投影公式：ratio = AP · AB / |AB|^2
    # 表示点 P 沿轴方向"走了多少比例"。
    ratio = ((px - x0) * dx + (py - y0) * dy) / float(length_squared)

    # 由 ratio 反算出投影点在轴上的确切坐标。
    projected_x = x0 + ratio * dx
    projected_y = y0 + ratio * dy

    # 原始点到投影点的欧氏距离（勾股定理）。
    return ratio, math.hypot(px - projected_x, py - projected_y)


def axis_point(ratio, axis_start, axis_end):
    """根据比例值在标定轴上取点，是 project_onto_axis 的逆运算。

    参数:
        ratio:       轴上的相对位置（0 = 起点，1 = 终点）。
        axis_start:  标定轴起点像素坐标。
        axis_end:    标定轴终点像素坐标。

    返回:
        (x, y) 像素坐标。常用于把换算后的厘米位置
        再画回画面上做可视化（比如画一个黄色十字）。
    """
    # 该函数与 project_onto_axis() 共用“起点 + ratio * 轴向量”
    # 的参数化定义；只要两端点不变，投影与回画坐标保持一致。
    # ratio 超出 [0,1] 时返回延长线上的点，同样不做边界截断。
    x0, y0 = axis_start
    x1, y1 = axis_end
    # 线性插值：起点 + 比例 * 全长。
    return x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)


def position_from_pixel(point, axis_start, axis_end, start_cm, end_cm):
    """把像素点换算成物理厘米位置（本项目的核心换算函数）。

    换算思路：先求像素点在标定轴上的投影比例 ratio，
    再把 ratio 线性映射到 [start_cm, end_cm] 区间。

    参数:
        point:       待换算的像素点 (px, py)。
        axis_start:  标定轴起点像素坐标。
        axis_end:    标定轴终点像素坐标。
        start_cm:    轴起点对应的物理厘米数（例如 0.0）。
        end_cm:      轴终点对应的物理厘米数（例如 25.0）。

    返回:
        (position_cm, ratio, distance)
        - position_cm: 换算出的厘米位置。
        - ratio:       投影比例（透传给调用方，便于画投影点）。
        - distance:    点到轴的垂直像素距离（可当作"偏离程度"参考）。

    异常:
        ValueError: 起止物理位置相同，无法建立比例关系。
    """
    # 一维输出有意只使用轴向分量。垂直距离不会改写 position_cm，
    # 这样相机略微俯仰或目标偏离轴线时，不会凭经验把二维偏差错误地
    # 换算成一维距离。需要补偿畸变或安装角时，应在进入本函数前完成。
    if start_cm == end_cm:
        # 两个标定位置一样，分母为零，无法换算。
        raise ValueError("physical calibration positions must be different")

    # 第一步：像素 -> 轴上比例 + 偏离距离。
    ratio, distance = project_onto_axis(point, axis_start, axis_end)

    # 第二步：比例 -> 厘米（线性插值）。
    # 注意：即使点偏离轴线较远也照样换算，
    # distance 只作参考，不参与厘米计算。
    return start_cm + ratio * (end_cm - start_cm), ratio, distance


class AdaptiveAlphaBetaFilter:
    """自适应增益的 alpha-beta 滤波器（常数速度模型）。

    经典 alpha-beta 滤波 = 简化版卡尔曼滤波：
      预测:  x_pred = x + vx * dt
      修正:  x = x_pred + alpha * 误差
             vx += beta * 误差 / dt

    "自适应"体现在：增益 alpha / beta 随"预测误差大小"动态变化——
      - 误差小（目标平稳）→ 低增益，重平滑、压抖动；
      - 误差大（目标突变）→ 高增益，快跟随、减滞后。
    这样比固定增益更能兼顾平滑与低延迟。

    参数 reset_ms: 距上次成功测量超过该毫秒数后，调用 mark_missing
                   会彻底清空状态（防止用过期的速度外推）。
    """
    # 状态所有权：调用方每帧最多调用 update() 或 mark_missing()
    # 中的一个。update() 是唯一会产生新估计的入口，mark_missing()
    # 只负责在确认超时后丢弃陈旧状态，不会给出预测坐标。
    # 输出坐标跟随测量但经过平滑；输出 vx/vy 仅表示像素域速度。

    def __init__(self, reset_ms=250):
        self.reset_ms = reset_ms  # 超时复位阈值（毫秒）
        self.reset()

    def reset(self):
        """清空滤波状态，回到"从未见过目标"的初始情形。"""
        # reset 后的第一次 update() 会直接采用测量值，避免在没有
        # 历史观测时凭空生成速度或以零位置拉扯首帧结果。
        self.x = None       # 当前估计的 x 坐标（None 表示尚未初始化）
        self.y = None       # 当前估计的 y 坐标
        self.vx = 0.0       # 估计的 x 方向速度（像素/秒）
        self.vy = 0.0       # 估计的 y 方向速度（像素/秒）
        self.last_ms = None  # 最近一次 update 的时间戳（毫秒）

    def update(self, measured_x, measured_y, now_ms):
        """输入一帧测量值，返回滤波后的 (x, y)。

        参数:
            measured_x, measured_y: 本帧测得的像素坐标。
            now_ms:                 当前时间戳（毫秒）。

        返回:
            (x, y) 滑动后的坐标。第一帧直接原样返回测量值。
        """
        # measured_x/measured_y 应来自同一个源帧的同一目标中心。
        # now_ms 应单调推进；异常时间戳会被 dt 的上下限限制，
        # 但长期使用非单调时间仍会让 last_ms 语义变差。
        # --- 第一帧：没有历史状态，直接用测量值初始化 ---
        if self.x is None:
            self.x = float(measured_x)
            self.y = float(measured_y)
            self.last_ms = now_ms
            return self.x, self.y

        # --- 计算时间间隔 dt（秒），并夹紧到合理范围 ---
        # 下限 0.005s：防止时间戳相同或倒退导致除零/数值爆炸；
        # 上限 0.100s：防止隔了很久才来一帧时，用陈旧速度外推过远。
        dt = max(0.005, min(0.100, (now_ms - self.last_ms) * 0.001))

        # --- 预测步：按恒定速度模型先"猜"一次目标位置 ---
        predicted_x = self.x + self.vx * dt
        predicted_y = self.y + self.vy * dt

        # --- 计算测量值与预测值之间的误差（新息） ---
        error_x = measured_x - predicted_x
        error_y = measured_y - predicted_y
        error = math.hypot(error_x, error_y)

        # --- 自适应增益：误差越大，越相信测量值 ---
        # motion 是误差驱动的增益调度量，不是目标运动概率；
        # 即使目标静止，只要测量跳变很大也会提高跟随速度。
        # motion 把误差归一化到 [0,1]：
        #   误差 ≤ 10 像素 → motion ≈ 0（平稳，多平滑）
        #   误差很大       → motion ≈ 1（突变，多跟随）
        # 用平方让中间区域更偏向"平滑"一侧。
        motion = min(1.0, error / 10.0) ** 2

        # alpha 控制位置修正幅度：0.20（强平滑）~ 0.95（几乎直接用测量值）。
        alpha = 0.20 + (0.95 - 0.20) * motion
        # beta  控制速度修正幅度：0.01（速度稳定）~ 0.12（快速更新速度）。
        beta = 0.01 + (0.12 - 0.01) * motion

        # --- 修正步：位置 = 预测 + alpha * 误差 ---
        self.x = predicted_x + alpha * error_x
        self.y = predicted_y + alpha * error_y

        # --- 速度修正：把误差按比例摊到速度上（单位换算 /dt） ---
        # 除以 dt 是为了把像素级位置误差换算为像素/秒的速度修正；
        # dt 已经在前面限幅，因此极端帧间隔不会放大为数值溢出。
        self.vx += beta * error_x / dt
        self.vy += beta * error_y / dt

        self.last_ms = now_ms
        return self.x, self.y

    def mark_missing(self, now_ms):
        """本帧没有检测到目标时调用；超时则复位整个滤波器。

        逻辑：如果距上次成功测量已超过 reset_ms（默认 250ms），
        说明目标真的丢了，清空状态避免后续用错误的旧速度外推。
        未超时则什么都不做——短时漏检时保留速度，
        下一帧检测恢复后仍能接着平滑。
        """
        # 短时缺失保留状态的代价是恢复后可能沿旧速度短暂外推，
        # 好处是遮挡一两帧时不必重新从零初始化。reset_ms 是这两者
        # 的时间边界，调用方应根据相机帧率和允许遮挡时长评估取值。
        if self.last_ms is not None and now_ms - self.last_ms >= self.reset_ms:
            self.reset()


def validate_calibration(axis_start, axis_end, start_cm, end_cm, width, height):
    """程序启动时校验标定参数是否合法（防止运行到一半才报错）。

    检查项:
        1. 图像宽高必须为正数；
        2. 两个标定端点必须都落在图像范围内；
        3. 调用一次 position_from_pixel，顺带验证
           端点不重合、物理起止位置不相同（否则内部会抛异常）。

    异常:
        ValueError: 任一检查不通过。
    """
    # 校验只覆盖确定性几何错误，不验证相机安装距离、镜头视场角或
    # 标定值是否符合真实钢轨；这些量必须通过实际安装测量确认。
    # 该函数没有返回值，全部通过表示标定可被后续换算函数接受。
    # 1) 图像尺寸必须是正数。
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")

    # 2) 每个标定端点都必须在画面内（x ∈ [0, width)，y ∈ [0, height)）。
    for point in (axis_start, axis_end):
        if not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError("calibration point is outside the image")

    # 3) 试算一次换算，把"端点重合"和"物理位置相同"两类错误
    #    在启动阶段就暴露出来（内部会检查并抛 ValueError）。
    position_from_pixel(axis_start, axis_start, axis_end, start_cm, end_cm)
