"""保存客观对照图。所有组使用相同样本和概率范围。"""
# 从 CSV 读取训练和评估记录，通过命令行参数确定要绘图的实验目录。
import csv
import os
import sys
from pathlib import Path

# 本脚本独立执行。无需导入训练模块或载入 CUDA 和 PyTorch。
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import matplotlib
# 在导入 pyplot 前选择无窗口的 Agg 后端，使训练子进程可以直接将图表写入磁盘。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# 每行展示一个样本，最多展示四个。固定返回二维坐标轴数组，只有一行时也能按行列访问。
def visualize(x, y, p, dest):
    n = min(4, len(x))
    fig, axes = plt.subplots(n, 4, figsize=(10, 2.5*n), squeeze=False)
    for i in range(n):
        # 概率图反映模型的输出概率，不能替代内部注意力权重。
        axes[i, 0].imshow(x[i].transpose(1, 2, 0))
        # 第二列取出单通道参考掩码，黑色表示背景，白色表示标注的裂缝区域。
        axes[i, 1].imshow(y[i, 0], cmap="gray", vmin=0, vmax=1)
        # 所有样本共用 0 至 1 的色阶，最后一列将概率不低于 0.5 的像素判为裂缝。
        axes[i, 2].imshow(p[i, 0], cmap="magma", vmin=0, vmax=1)
        axes[i, 3].imshow(p[i, 0] >= .5, cmap="gray", vmin=0, vmax=1)
        # 隐藏像素坐标和边框，只在首行添加列标题，便于逐行对比同一张照片的结果。
        for ax in axes[i]:
            ax.axis("off")
    for ax, title in zip(axes[0], ["Image", "Region label", "Probability", "Prediction"]):
        ax.set_title(title)
    # 自动调整子图间距并导出对照图，保存后释放画布，避免连续绘图占用过多内存。
    fig.tight_layout()
    fig.savefig(dest, dpi=125)
    plt.close(fig)


# 汇总图左侧展示每轮验证表现，右侧对比各组最佳模型在指定集合上的分数。
def summarize(histories, results, root):
    # 跨组比较统一使用 Dice 和 IoU，各组的训练损失定义不同。
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # CSV 读出的轮次和分数是字符串，需先转成数值。试跑只有一个点时用标记显示。
    for g, rows in histories.items():
        axes[0].plot([int(r["epoch"]) for r in rows], [float(r["val_dice"]) for r in rows],
                     label=g, marker="." if len(rows)==1 else None)
    # 固定纵轴范围并标明组别，以免坐标范围不同造成性能差距的视觉偏差。
    axes[0].set(xlabel="Epoch", ylabel="Validation Dice", ylim=(0, 1))
    axes[0].legend(ncol=3)
    # 以组别序号为中心，左右各偏移半个柱宽，使同一组的 Dice 和 IoU 并排显示。
    idx = np.arange(len(results))
    for key, offset in [("dice", -.19), ("iou", .19)]:
        axes[1].bar(idx+offset, [float(r[key]) for r in results], .38, label=key.upper())
    # 横轴沿用汇总表的组别顺序，纵轴名称取自实际评估集合，区分验证结果与测试结果。
    axes[1].set_xticks(idx, list(histories))
    axes[1].set(ylabel=results[0]["split"].capitalize()+" score", ylim=(0, 1))
    axes[1].legend()
    # 每次用当前已完成的全部组别更新汇总图，保存到本次实验的根目录。
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)


# 以汇总表为入口，只读取已有评估结果的组，并兼容带 BOM 的 CSV 文件。
def render(root):
    """从持久化数据重绘，无需重新执行模型。"""
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        results = list(csv.DictReader(f))
    # 按汇总表中的顺序定位各组文件夹，使左侧曲线图例与右侧柱状图标签顺序一致。
    histories = {}
    for row in results:
        group = row["group"]
        folder = root / group
        # 逐行读取该组的训练历史，随后确定示例数组和对应图片的路径。
        with (folder / "history.csv").open(encoding="utf-8-sig", newline="") as f:
            histories[group] = list(csv.DictReader(f))
        source, dest = folder / "examples.npz", folder / "examples.png"
        # 仅在示例图缺失或数组更新时重绘。读取归档时关闭对象反序列化，只使用数值数组。
        if source.exists() and (not dest.exists() or dest.stat().st_mtime_ns < source.stat().st_mtime_ns):
            with np.load(source, allow_pickle=False) as data:
                visualize(data["x"], data["y"], data["p"], dest)
    # 循环结束后一次性绘制跨组对比图，避免每读一组就重新绘制同一幅图。
    summarize(histories, results, root)


# 从训练脚本启动时使用传入的目录，直接运行且未指定目录时默认读取正式实验结果。
if __name__ == "__main__":
    render(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "outputs/formal")
