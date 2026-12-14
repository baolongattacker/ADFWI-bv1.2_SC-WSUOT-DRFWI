"""可复用单面板绘图。调用方控制画布、图例、色标和保存，不在此处做评价。"""

import numpy as np

from .data import _array


def pixel_extent_km(grid):
    """以规则网格节点为像素中心，返回 imshow 的 [左,右,下,上] 外边界（km）。"""
    x, z = grid.x_m, grid.z_m
    dx = (x[-1] - x[0]) / (len(x) - 1)
    dz = (z[-1] - z[0]) / (len(z) - 1)
    return ((x[0] - dx / 2) / 1000, (x[-1] + dx / 2) / 1000,
            (z[-1] + dz / 2) / 1000, (z[0] - dz / 2) / 1000)


def _image(ax, field, grid, limits, cmap):
    """绘制 [z,x] 模型场，深度向下，返回用于共享色标的 AxesImage。"""
    image = ax.imshow(field, origin="upper", extent=pixel_extent_km(grid), aspect="equal",
                      interpolation="nearest", cmap=cmap, vmin=limits[0], vmax=limits[1],
                      rasterized=True)
    ax.set(xlabel="Distance (km)", ylabel="Depth (km)")
    return image


def draw_velocity(ax, vp, grid, style):
    """在给定 Axes 绘制完整物理速度（m/s），返回图像对象。"""
    field = _array("vp", vp, 2, grid.vp_true.shape)
    return _image(ax, field, grid, style.vp_limits_m_s, style.vp_cmap)


def draw_error(ax, error, grid, style):
    """绘制有符号速度误差（m/s），隐藏共同评价域外节点，返回图像对象。"""
    field = _array("error", error, 2, grid.vp_true.shape)
    ax.set_facecolor("#eeeeee")
    return _image(ax, np.ma.array(field, mask=~grid.eval_mask),
                  grid, style.error_limits_m_s, style.error_cmap)


def draw_profile(ax, velocity, depth, style, *, label=None):
    """叠加单条速度剖面（m/s、m），style 为单条曲线的样式字典，返回 Line2D。"""
    z = _array("depth", depth, 1)
    vp = _array("velocity", velocity, 1, z.shape)
    if z.size < 2 or np.any(np.diff(z.astype(float)) <= 0):
        raise ValueError("depth must increase")
    line, = ax.plot(vp, z / 1000, label=label, **style)
    ax.set(xlabel="Vp (m/s)", ylabel="Depth (km)", ylim=(z[-1] / 1000, z[0] / 1000))
    return line


def draw_gather(ax, gather, time_s, receiver_x_m, limit, cmap="gray"):
    """在单个 Axes 绘制 [时间,道] 炮集，接收点按物理坐标排序，返回图像。"""
    order = np.argsort(receiver_x_m)
    x = np.asarray(receiver_x_m)[order] / 1000
    if x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("gather requires distinct receiver positions")
    if np.allclose(np.diff(x), x[1] - x[0]):
        dx, dt = (x[1] - x[0]) / 2, (time_s[1] - time_s[0]) / 2
        image = ax.imshow(gather[:, order], origin="upper", aspect="auto", interpolation="nearest",
                          extent=(x[0]-dx, x[-1]+dx, time_s[-1]+dt, time_s[0]-dt),
                          cmap=cmap, vmin=-limit, vmax=limit, rasterized=True)
    else:
        image = ax.pcolormesh(x, time_s, gather[:, order], shading="nearest", cmap=cmap,
                              vmin=-limit, vmax=limit, rasterized=True)
        ax.invert_yaxis()
    return image


def draw_trace(ax, trace, time_s, style, *, label):
    """叠加一条未归一化的物理记录，时间单位 s，返回曲线。"""
    return ax.plot(time_s, trace, label=label, **style)[0]


def draw_history(ax, steps, values, style, *, label, markers=False):
    """绘制实际接受步上的指标，仅连接传入的同口径采样点。"""
    return ax.plot(steps, values, label=label, marker="o" if markers else None,
                   markersize=3, **style)[0]
