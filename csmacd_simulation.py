# -*- coding: utf-8 -*-
"""
选题11：CSMA/CD 退避算法的 AI 优化探索
================================================
用 Python 模拟 CSMA/CD 协议的二进制指数退避(BEB)算法，在不同负载下测量
信道利用率；并设计一个基于"冲突历史"的可解释自适应退避策略(CAB)，
对比两者的信道利用率与冲突概率。

仿真模型（时隙化 slotted CSMA/CD，参照以太网半双工信道）
------------------------------------------------------
* 以"帧传输时间"为归一化单位:  frame_time = 1.0
* 传播时延 tau，归一化时延 a = tau / frame_time （以太网 a 约 0.01~0.1）
* 争用/冲突检测时隙 slot = 2*tau
* 一个帧的传输占用 frame_slots = frame_time / slot 个时隙
* 1-坚持 CSMA/CD：站点检测到信道空闲即刻发送；多站同时发送即冲突

站点状态
--------
  IDLE(无帧) --到达新帧--> 待发(退避计数=0 时可在空闲信道发送)
  每个时隙内：0 站就绪=信道空闲；1 站就绪=成功发送(占 frame_slots 时隙)；
  >=2 站就绪=冲突(冲突检测占 1 个时隙，参与站点进入退避)。
  退避计数每个时隙递减（标准离散 CSMA/CD 模型）。

两种退避算法
------------
1) BEB（标准二进制指数退避，IEEE 802.3）:
   第 k 次连续冲突后，在 [0, 2^min(k,10) - 1] 个时隙随机取退避值；
   发送成功后退避级数 k 立刻复位为 0（下次冲突又从最小窗口 2 开始）。

2) CAB（Collision-history Adaptive Backoff，本文设计的自适应策略）:
   站点维护一个"跨帧持久"的退避级数 k，它即本站的冲突历史：
     * 冲突时：k <- k + 1，退避窗口 W = 2^min(k, K_cap)   （指数增长，抑制突发拥塞）
     * 成功时：k <- max(0, k - decay_step)                （"逐级递减"而非清零）
   设计逻辑（可解释）：
     BEB 在每次成功后将 k 清零，下一帧又从小窗口(2)开始。当站点数较多时，多站同时
     "重新变小窗口"会在一次成功之后立即引发一整轮冲突（post-success burst），白白
     浪费信道。CAB 用一个随冲突历史演化、随成功逐级衰减的级数 k 来"记住"网络拥塞
     程度：冲突多则快速拉大窗口抑制冲突，网络转空闲则逐步收缩窗口降低时延——从而在
     不牺牲（甚至提升）信道利用率的前提下显著降低冲突概率。
     另加"空载遗忘"：若站点已连续 reset_gap 个时隙无帧（说明是突发/低负载场景），
     则清空历史 k，使新到帧能以小窗口快速接入，避免在低负载下反而增大时延。
     decay_step=5、K_cap=10、reset_gap=10 为经仿真实测选出的参数。

指标定义
--------
  信道利用率 U = 成功传输时间 / 仿真总时间
               = (成功帧数 * frame_time) / (仿真总时隙数 * slot)
  冲突概率 P_c = 冲突次数 / (冲突次数 + 成功次数)
  平均接入时延 D = 各成功帧从"生成/入队"到"发送成功"的平均时间
"""

import math
import random
import numpy as np

INF = float("inf")


def simulate_csmacd(
    n_stations,
    arrival_rate=None,
    saturated=False,
    a=0.01,
    n_slots=200_000,
    adaptive=False,
    decay_step=5,
    k_cap=10,
    reset_gap=10,
    max_retries=16,
    seed=0,
):
    """运行一次 CSMA/CD 时隙仿真，返回性能指标字典。"""
    rng = random.Random(seed)

    slot = 2.0 * a                         # 争用时隙长度
    frame_slots = max(1, int(round(1.0 / slot)))   # 一个帧占用的时隙数
    p_arrival = 0.0 if saturated else min(1.0, (arrival_rate or 0.0) * slot)

    # ---- 站点状态 ----
    active = [False] * n_stations     # 是否持有待发帧
    backoff = [0] * n_stations        # 剩余退避时隙数（0=就绪）
    collision_cnt = [0] * n_stations  # BEB: 连续冲突级数 k
    klevel = [0] * n_stations         # CAB: 持久退避级数 k（跨帧保留的冲突历史）
    idle_since = [0.0] * n_stations   # CAB: 站点最近一次变为"无帧"的时刻
    retries = [0] * n_stations        # 当前帧已重传次数
    enqueue = [0.0] * n_stations      # 当前帧入队时刻（用于时延统计）

    t = 0
    busy_until = 0
    n_success = 0
    n_collision = 0
    delay_sum = 0.0

    def activate(i):
        # 新帧入队：复位重传计数与 BEB 级数；但 CAB 的冲突历史 klevel 跨帧保留
        # （这正是"基于冲突历史"的关键——不在每帧开始时清空历史）
        if t - idle_since[i] > reset_gap:
            # 站点已长时间空载（无帧积压）-> 瞬时负载低，清空冲突历史，
            # 使新帧能以小窗口快速接入；若持续有帧积压(gap 很小)则保留历史以抑制冲突
            klevel[i] = 0
        active[i] = True
        backoff[i] = 0
        collision_cnt[i] = 0
        retries[i] = 0
        enqueue[i] = t

    def process_arrivals(step):
        """在 step 个时隙内为"无帧"站点产生新帧（每站每时隙概率 p_arrival）。"""
        if saturated or p_arrival <= 0.0 or step <= 0:
            return
        pr = -math.expm1(step * math.log1p(-p_arrival))   # 1-(1-p)^step
        for i in range(n_stations):
            if not active[i] and rng.random() < pr:
                activate(i)

    if saturated:
        for i in range(n_stations):
            activate(i)

    while t < n_slots:
        # ---------- 信道忙: 快进并递减退避计数 ----------
        if t < busy_until:
            step = busy_until - t
            for i in range(n_stations):
                b = backoff[i]
                if b:
                    backoff[i] = b - step if b > step else 0
            process_arrivals(step)
            t = busy_until
            continue

        # ---------- 信道空闲: 统计就绪站点 ----------
        ready = [i for i in range(n_stations) if active[i] and backoff[i] == 0]
        m = len(ready)

        if m == 0:
            # 批量跳到下一个事件：退避到期 或 新帧到达
            wait_bo = min((backoff[i] for i in range(n_stations)
                           if active[i] and backoff[i] > 0), default=INF)
            n_idle = n_stations - sum(1 for i in range(n_stations) if active[i])
            if (not saturated) and n_idle > 0 and p_arrival > 0:
                p_any = -math.expm1(n_idle * math.log1p(-p_arrival))
                wait_ar = 0 if p_any >= 1 else int(math.log(rng.random())
                                                   / math.log1p(-p_any))
            else:
                wait_ar = INF
            step = min(wait_bo, wait_ar)
            if step == INF:          # 不会再有事件
                break
            step = max(1, step)
            t += step
            for i in range(n_stations):
                b = backoff[i]
                if b:
                    backoff[i] = b - step if b > step else 0
            process_arrivals(step)
            continue

        if m == 1:
            # ---------- 成功发送 ----------
            i = ready[0]
            n_success += 1
            delay_sum += (t - enqueue[i]) + 1.0        # 含 1 个帧的传输时间
            busy_until = t + frame_slots
            active[i] = False
            idle_since[i] = t
            if adaptive:
                # CAB：成功后退避级数"逐级递减"（而非像 BEB 那样清零），
                #      保留对当前网络负载的记忆，避免成功后的冲突突发
                klevel[i] = max(0, klevel[i] - decay_step)
            else:
                collision_cnt[i] = 0                   # BEB 级数复位
            if saturated:                              # 饱和: 立刻产生下一帧
                activate(i)
            continue

        # ---------- 冲突 ----------
        n_collision += 1
        for i in ready:
            retries[i] += 1
            if adaptive:
                klevel[i] += 1
                window = 2 ** min(klevel[i], k_cap)     # CAB：指数增大窗口
            else:
                collision_cnt[i] += 1
                window = 2 ** min(collision_cnt[i], 10)  # BEB: 2^k，上限 1024
            backoff[i] = rng.randrange(int(window))
            if retries[i] > max_retries:      # 超过最大重传
                collision_cnt[i] = 0          # 复位重传状态（klevel 冲突历史仍保留）
                retries[i] = 0
                if saturated:
                    enqueue[i] = t            # 饱和: 丢弃后接新帧, 继续竞争
                else:
                    active[i] = False         # 非饱和: 丢弃该帧
                    idle_since[i] = t
        busy_until = t + 1                     # 冲突检测占用 1 个时隙

    sim_time = min(t, n_slots) * slot
    utilization = n_success / sim_time if sim_time > 0 else 0.0
    throughput = utilization                       # 归一化后含义相同
    attempts = n_success + n_collision
    collision_prob = n_collision / attempts if attempts > 0 else 0.0
    mean_delay = delay_sum / n_success if n_success > 0 else 0.0

    return {
        "utilization": utilization,
        "collision_prob": collision_prob,
        "throughput": throughput,
        "mean_delay": mean_delay,
        "n_success": n_success,
        "n_collision": n_collision,
    }


def run_avg(n_seeds=3, **kwargs):
    """多随机种子求平均。"""
    res = [simulate_csmacd(seed=s, **kwargs) for s in range(n_seeds)]
    keys = ["utilization", "collision_prob", "throughput", "mean_delay"]
    return {k: float(np.mean([r[k] for r in res])) for k in keys}


# ----------------------------------------------------------------------
# 扫描实验
# ----------------------------------------------------------------------
def sweep_stations(station_list, a=0.01, n_slots=200_000, n_seeds=3):
    """饱和模式下扫描站点数 N。"""
    out = {"N": station_list, "beb": [], "cab": []}
    for N in station_list:
        out["beb"].append(run_avg(n_seeds=n_seeds, n_stations=N, saturated=True,
                                  a=a, n_slots=n_slots, adaptive=False))
        out["cab"].append(run_avg(n_seeds=n_seeds, n_stations=N, saturated=True,
                                  a=a, n_slots=n_slots, adaptive=True))
    return out


def sweep_load(load_list, n_stations=20, a=0.01, n_slots=200_000, n_seeds=3):
    """固定站点数，扫描总提供负载 G = N * arrival_rate。"""
    out = {"G": load_list, "beb": [], "cab": []}
    for G in load_list:
        lam = G / n_stations
        out["beb"].append(run_avg(n_seeds=n_seeds, n_stations=n_stations,
                                  arrival_rate=lam, a=a, n_slots=n_slots,
                                  adaptive=False))
        out["cab"].append(run_avg(n_seeds=n_seeds, n_stations=n_stations,
                                  arrival_rate=lam, a=a, n_slots=n_slots,
                                  adaptive=True))
    return out


# ----------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def make_plots(sweep_n, sweep_g, a, save_path="csmacd_results.png"):
    plt = _style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (ax1, ax2), (ax3, ax4) = axes

    N = sweep_n["N"]
    ax1.plot(N, [r["utilization"] for r in sweep_n["beb"]], "o-",
             color="#d62728", label="标准 BEB")
    ax1.plot(N, [r["utilization"] for r in sweep_n["cab"]], "s-",
             color="#1f77b4", label="自适应 CAB")
    ax1.set_xlabel("站点数 N（饱和负载）")
    ax1.set_ylabel("信道利用率 U")
    ax1.set_title("(a) 信道利用率 vs 站点数")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    G = sweep_g["G"]
    ax2.plot(G, [r["utilization"] for r in sweep_g["beb"]], "o-",
             color="#d62728", label="标准 BEB")
    ax2.plot(G, [r["utilization"] for r in sweep_g["cab"]], "s-",
             color="#1f77b4", label="自适应 CAB")
    ax2.set_xlabel("总提供负载 G")
    ax2.set_ylabel("信道利用率 U")
    ax2.set_title("(b) 利用率 vs 提供负载")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3.plot(G, [r["collision_prob"] for r in sweep_g["beb"]], "o-",
             color="#d62728", label="标准 BEB")
    ax3.plot(G, [r["collision_prob"] for r in sweep_g["cab"]], "s-",
             color="#1f77b4", label="自适应 CAB")
    ax3.set_xlabel("总提供负载 G")
    ax3.set_ylabel("冲突概率 P_c")
    ax3.set_title("(c) 冲突概率 vs 提供负载")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    ax4.plot(G, [r["mean_delay"] for r in sweep_g["beb"]], "o-",
             color="#d62728", label="标准 BEB")
    ax4.plot(G, [r["mean_delay"] for r in sweep_g["cab"]], "s-",
             color="#1f77b4", label="自适应 CAB")
    ax4.set_xlabel("总提供负载 G")
    ax4.set_ylabel("平均接入时延 D（帧时间）")
    ax4.set_title("(d) 平均接入时延 vs 提供负载")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    fig.suptitle(f"CSMA/CD 退避算法对比：标准 BEB vs 自适应 CAB（a={a}）", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=130)
    print(f"[已保存] 对比曲线 -> {save_path}")
    return fig


def _print_table(title, xs, xlabel, sweep):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    print(f"{xlabel:>8} | {'BEB利用率':>10} {'CAB利用率':>10} | "
          f"{'BEB冲突率':>10} {'CAB冲突率':>10} | {'BEB时延':>9} {'CAB时延':>9}")
    print("-" * 88)
    for x, rb, rc in zip(xs, sweep["beb"], sweep["cab"]):
        print(f"{x:>8.2f} | {rb['utilization']:>10.4f} {rc['utilization']:>10.4f} | "
              f"{rb['collision_prob']:>10.4f} {rc['collision_prob']:>10.4f} | "
              f"{rb['mean_delay']:>9.2f} {rc['mean_delay']:>9.2f}")


if __name__ == "__main__":
    A = 0.05            # 归一化传播时延
    SLOTS = 100_000     # 每次仿真时隙数
    SEEDS = 3           # 随机种子数

    print(f">>> 参数: a={A}, 每帧 {max(1, round(1/(2*A)))} 时隙, "
          f"仿真 {SLOTS} 时隙 x {SEEDS} 种子")

    print(">>> 扫描: 饱和负载下站点数 ...")
    sn = sweep_stations([2, 4, 6, 8, 10, 15, 20, 30, 40, 60],
                        a=A, n_slots=SLOTS, n_seeds=SEEDS)

    print(">>> 扫描: 固定 20 站点, 提供负载 ...")
    sg = sweep_load([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0],
                    n_stations=20, a=A, n_slots=SLOTS, n_seeds=SEEDS)

    _print_table("饱和负载: 利用率/冲突率/时延 vs 站点数", sn["N"], "N", sn)
    _print_table("固定 20 站点: 利用率/冲突率/时延 vs 提供负载", sg["G"], "G", sg)

    make_plots(sn, sg, A)

    # ---- 自检: 对比 CAB 相对 BEB 的利用率增益 ----
    print("\n>>> 自检(CAB vs BEB, 站点数扫描):")
    gain_u, gain_c = [], []
    for N, rb, rc in zip(sn["N"], sn["beb"], sn["cab"]):
        du = rc["utilization"] - rb["utilization"]
        dc = rc["collision_prob"] - rb["collision_prob"]
        gain_u.append(du)
        gain_c.append(dc)
        print(f"    N={N:>3}: ΔU={du:+.4f}  ΔPc={dc:+.4f}")
    print(f"全部 N 上 CAB 利用率平均提升 {np.mean(gain_u):+.4f}, "
          f"冲突率平均降低 {np.mean(gain_c):+.4f}")

