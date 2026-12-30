"""直接运行启动或续训 A–F。--smoke 用独立目录试跑，完全不使用测试集。"""
# 命令行参数决定是否试跑，CSV 和 JSON 分别保存逐轮指标与实验配置。
import argparse
import csv
import json
import os
# 用独立进程生成图表。单调时钟用于计算耗时，系统日期时间用于标记日志。
import subprocess
import sys
import time
from datetime import datetime
# 仅本进程令 MKL 串行计算，避免它与 PyTorch 各自初始化一份 OpenMP。
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import numpy as np
import torch
# 从数据模块获取划分和缓存接口，从模型模块读取六组配置、网络及损失函数。
from dataset import BASE, SIZE, scan, prepare
from model import GROUPS, UNet, objective

# 固定种子为 42，每批 8 张，最多训练 50 轮，验证 Dice 连续 10 轮未提高时停止。
SEED, BATCH, EPOCHS, PATIENCE = 42, 8, 50, 10
# 优先使用可用的 CUDA 设备，仅在 GPU 上启用自动混合精度训练。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda"


# 为每条记录添加时间戳并立即输出到控制台，便于观察长时间运行的进度。
def log(*items):
    line = " ".join([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *map(str, items)])
    print(line, flush=True)
    # 以追加模式写入进度文件，续训时保留上一次运行的日志。
    with (root / "progress.log").open("a", encoding="utf-8") as file:
        print(line, file=file)


# 统一处理最佳模型和续训检查点的保存，调用方决定需要保留哪些状态。
def save(obj, file):
    # 写入新文件后一次替换，避免中途停止时破坏上一轮检查点。
    tmp = file.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(file)


# 用首行字典的键确定列名和顺序，写入带 BOM 的 UTF-8 文件，便于表格软件识别中文。
def table(rows, file):
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        # 每次用传入的完整记录重写表头和数据，续训后不会重复追加已完成的轮次。
        writer.writeheader()
        writer.writerows(rows)


# 批次生成器同时服务于训练和评估，未传入轮次时按缓存顺序读取。
def batches(data, epoch=None):
    # 训练数据每轮随机排列，所有组使用完全相同的样本次序。
    order = np.arange(len(data))
    # 轮次参与随机种子的计算，既能逐轮打乱，又可在续训时恢复该轮应有的次序。
    if epoch is not None:
        np.random.default_rng(SEED + epoch).shuffle(order)
    # 按索引取出当前批次再送入计算设备，末批不足 BATCH 张时也保留。
    for i in range(0, len(order), BATCH):
        raw = torch.from_numpy(data[order[i:i+BATCH]]).to(DEVICE)
        # 把 NHWC 转为 NCHW。仅将 RGB 除以 255，第四通道的二值标签保持 0 和 1。
        x = raw[..., :3].permute(0, 3, 1, 2).float().div_(255.)
        y = raw[..., 3:].permute(0, 3, 1, 2).float()
        yield x, y


# 切换到训练模式，使批归一化层使用当前批次的统计量并更新运行均值与方差。
def train_epoch(net, data, epoch, alpha, optim, scaler, group):
    net.train()
    total = torch.zeros((), device=DEVICE)
    # 用单调时钟记录本轮耗时。各批次独立更新参数，反向传播前清掉上一次的梯度。
    start = time.monotonic()
    for step, (x, y) in enumerate(batches(data, epoch), 1):
        optim.zero_grad(set_to_none=True)
        # 自动混合精度的上下文只覆盖网络前向计算，输出为未经阈值处理的像素分数。
        with torch.autocast(DEVICE, enabled=AMP):
            logits = net(x)
        # 混合精度前向，损失计算保留单精度，梯度缩放后更新。
        loss = objective(logits, y, alpha)
        scaler.scale(loss).backward()
        # 缩放器在更新前检查梯度，发现溢出时可跳过本次更新，并为下一批调整缩放倍数。
        scaler.step(optim)
        scaler.update()
        # 先分离计算图，再按批次实际样本数累计损失，避免末批样本较少时权重偏大。
        total += loss.detach() * len(x)
        if step == 1 or step % 75 == 0:
            # 首批及每隔 75 批记录一次进度，总批数按样本数除以批量大小向上取整。
            log(group, "epoch", epoch, "step", step, "/", (len(data)+BATCH-1)//BATCH,
                f"loss={loss.item():.5f}", f"{time.monotonic()-start:.1f}s")
    # 若累计损失出现 NaN 或无穷大则终止，否则返回整轮按样本数加权的平均损失。
    if not torch.isfinite(total):
        raise FloatingPointError("训练损失出现非有限值")
    return total.item() / len(data)


# 评估阶段关闭梯度记录，并让批归一化层使用训练期间保存的统计量。
@torch.inference_mode()
def evaluate(net, data, alpha, dest=None):
    """以 0.5 概率阈值在整套数据上汇总前景像素 TP、FP、FN。"""
    net.eval()
    # 用 64 位整数累计三种像素计数，损失单独累加，直到遍历完整个集合。
    counts = torch.zeros(3, device=DEVICE, dtype=torch.int64)
    total = torch.zeros((), device=DEVICE)
    for i, (x, y) in enumerate(batches(data)):
        # 前向计算沿用训练时的精度设置，损失按当前批次的实际样本数累加。
        with torch.autocast(DEVICE, enabled=AMP):
            z = net(x)
        total += objective(z, y, alpha) * len(x)
        # Sigmoid(0) 等于 0.5。直接比较分数与零，依次统计正确前景、误检和漏检。
        pred, truth = z >= 0, y.bool()
        counts += torch.stack([(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()])
        # 仅在指定输出路径时，才从首批保留前四张图像、参考掩码及对应的前景概率。
        if i == 0 and dest is not None:
            # 训练进程只保存绘图数据，不加载 Matplotlib 的数值库。
            np.savez(dest, x=x[:4].cpu().numpy(), y=y[:4].cpu().numpy(),
                     p=z[:4].float().sigmoid().cpu().numpy())
    # 采用全局像素计数，所有模型共享同一指标定义。
    if not torch.isfinite(total):
        raise FloatingPointError("评估损失出现非有限值")
    tp, fp, fn = counts.tolist()
    # 精确率和召回率分别以预测前景和真实前景为分母，各项计数比值均防止分母为零。
    return dict(loss=total.item()/len(data), precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), dice=2*tp/max(1, 2*tp+fp+fn),
                iou=tp/max(1, tp+fp+fn), tp=tp, fp=fp, fn=fn)


# 按组别查出门控模式和 BCE 权重，每组建模前重设随机种子，使共用主干的初始权重一致。
def run_group(group, data, folder, smoke, config):
    mode, alpha = GROUPS[group]
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    # 采用通道末位的内存布局加速支持该格式的卷积运算，张量的逻辑维度仍为 NCHW。
    net = UNet(mode).to(device=DEVICE, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    scaler = torch.amp.GradScaler(DEVICE, enabled=AMP)
    # last.pt 用于续训，best.pt 用于最终评估。初始分数设为负数，首轮有效结果就能入选。
    last, best = folder / "last.pt", folder / "best.pt"
    history, best_score, best_epoch = [], -1., 0

    # 续训时恢复模型、优化器、梯度缩放器与历史最优轮次。
    if last.exists() and not smoke:
        state = torch.load(last, map_location="cpu", weights_only=True)
        # 恢复网络参数和 AdamW 的历史动量，并接续混合精度缩放器的状态。
        net.load_state_dict(state["net"])
        optim.load_state_dict(state["optim"])
        scaler.load_state_dict(state["scaler"])
        # 检查点中的 epoch 记录最佳轮次，已完成的总轮数则由历史记录长度给出。
        history, best_score, best_epoch = state["history"], state["score"], state["epoch"]
        del state
    log("start", group, mode, "BCE weight", alpha, "completed epochs", len(history))
    # 试跑前复制分割头权重，结束后与当前权重比较，检查优化器是否实际更新了参数。
    if smoke:
        before = net.head.weight.detach().clone()
    # 从下一轮开始训练。若距最佳轮次已达耐心值，则在启动新一轮之前结束循环。
    for epoch in range(len(history)+1, (1 if smoke else EPOCHS)+1):
        if history and len(history)-best_epoch >= PATIENCE:
            break
        # 先用训练集更新权重，再在验证集上评估本轮模型，计时包含这两个阶段。
        start = time.monotonic()
        loss = train_epoch(net, data["train"], epoch, alpha, optim, scaler, group)
        valid = evaluate(net, data["valid"], alpha)
        # 给验证指标统一添加 val_ 前缀，与训练损失和本轮耗时合并成一条历史记录。
        record = dict(epoch=epoch, train_loss=loss, **{"val_"+k:v for k,v in valid.items()},
                      seconds=round(time.monotonic()-start, 2))
        history.append(record)
        # 早停和权重选择只参考验证集 Dice，测试集不参与决策。
        if valid["dice"] > best_score:
            best_epoch, best_score = epoch, valid["dice"]
            save(net.state_dict(), best)
        # 每轮都保存当前训练状态及历史最佳信息，即使该轮未刷新最优分数也能从这里继续。
        save(dict(net=net.state_dict(), optim=optim.state_dict(), scaler=scaler.state_dict(),
                  history=history, score=best_score, epoch=best_epoch), last)
        table(history, folder / "history.csv")
        # 记录本轮分数和耗时。正式训练在保存完成后检查暂停标记，避免中断在半轮之中。
        log(group, epoch, f"val Dice={valid['dice']:.5f}", "best epoch", best_epoch,
            "seconds", record["seconds"])
        if not smoke and (folder.parent / "PAUSE").exists():
            log("PAUSED after saving epoch", epoch)
            sys.exit(0)

    # 若试跑后分割头权重逐元素保持不变，立即报错，提示检查梯度和优化步骤。
    if smoke and torch.equal(before, net.head.weight):
        raise RuntimeError(f"{group} 参数未更新")
    # 重新载入验证 Dice 最高的权重。试跑仍用验证集，正式实验才用测试集评估。
    net.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    split = "valid" if smoke else "test"
    log(group, "evaluating", split, "best epoch", best_epoch)
    # 评估时同时导出绘图样本，并将本组参数量、最佳轮次和各项指标汇总到同一条记录。
    metrics = evaluate(net, data[split], alpha, folder / "examples.npz")
    result = dict(group=group, attention=mode, alpha=alpha, parameters=sum(p.numel() for p in net.parameters()),
                  epochs=len(history), best_epoch=best_epoch, best_val_dice=best_score,
                  split=split, **metrics)
    # 将简要结果写入日志，向主流程返回完整指标和逐轮训练历史。
    log("completed", group, split, "Dice", round(metrics["dice"], 5))
    return result, history


# 启动时记录解释器、框架版本及计算设备，便于核对不同运行使用的实验环境。
def main(root, smoke):
    log("SMOKE" if smoke else "FORMAL", sys.executable, torch.__version__, DEVICE)
    if AMP:
        log(torch.cuda.get_device_name(), "AMP", AMP)
    # 扫描数据并将数据指纹、超参数和运行环境一起写入配置，作为正式续训时的核对依据。
    groups, fingerprint = scan()
    config = dict(fingerprint=fingerprint, size=SIZE, seed=SEED, batch=BATCH, max_epochs=EPOCHS,
                  patience=PATIENCE, lr=.001, weight_decay=.0001, groups=GROUPS, smoke=smoke,
                  torch=str(torch.__version__), device=DEVICE, amp=AMP)
    # 复用正式结果前逐字比较配置。若数据或训练设置改变，停止运行以避免混合不同实验。
    cfg = root / "config.json"
    encoded = json.dumps(config, indent=2)
    if not smoke and cfg.exists() and cfg.read_text(encoding="utf-8") != encoded:
        raise RuntimeError("训练配置或数据已变更，请保留旧结果并另设输出目录")
    cfg.write_text(encoded, encoding="utf-8")
    # 缓存只读，试跑截取两批训练样本和一批验证样本。
    arrays = {}
    for key, records in groups.items():
        # 扫描阶段仍检查所有划分，但试跑会跳过测试集缓存的准备和加载。
        if smoke and key == "test":
            continue
        # 只读映射当前集合，试跑取前 16 张训练图与前 8 张验证图，正式运行保留全部样本。
        arr = prepare(records, key, fingerprint)
        arrays[key] = arr[:2*BATCH if key=="train" else BATCH] if smoke else arr
    results = []
    # 依次处理六组实验，每组使用独立的目录，metrics.json 表示该组已完成最终评估。
    for group in GROUPS:
        folder = root / group
        receipt = folder / "metrics.json"
        # 每组开始前检查正式实验的暂停标记，若标记存在则不再启动下一组。
        if not smoke and (root / "PAUSE").exists():
            log("PAUSED before", group)
            return
        # 已完成的正式组直接读取指标，其余组进入训练流程，在组内判断是否需要续训。
        if not smoke and receipt.is_file():
            result = json.loads(receipt.read_text())
        else:
            result, _ = run_group(group, arrays, folder, smoke, config)
            # 先把本组结果完整写入临时文件再替换，使下次启动时不会读到只写了一部分的 JSON。
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
            tmp.replace(receipt)
        # 每完成或恢复一个组就更新汇总表，即使后续训练中断也能查看已有结果。
        results.append(result)
        table(results, root / "summary.csv")
        # 汇总结果先落盘。绘图单独运行，即使子进程异常也能继续下一组。
        try:
            # 用当前解释器的隔离模式绘图，超过 120 秒或返回非零状态时转入异常处理。
            subprocess.run([sys.executable, "-I", str(BASE / "figures.py"), str(root)],
                           check=True, timeout=120)
            log(group, "plots saved")
        # 记录绘图错误并保留已保存的指标。全部组完成后报告 GPU 张量分配的峰值内存。
        except (OSError, subprocess.SubprocessError) as error:
            log(group, "plotting failed, saved metrics retained", error)
    if AMP:
        log("peak allocated MiB", round(torch.cuda.max_memory_allocated()/2**20))
    log("ALL SIX COMPLETE", root)


# 解析试跑开关，默认执行正式训练。仅在直接启动脚本时进入这里。
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    # 为试跑和正式训练分别创建输出目录，防止短程检查覆盖完整实验结果。
    root = BASE / "outputs" / ("smoke" if args.smoke else "formal")
    root.mkdir(parents=True, exist_ok=True)
    # 操作系统进程锁防止重复点击运行时同时训练或写入检查点。
    with (BASE / "outputs" / "train.lock").open("a+b") as lock:
        try:
            # Windows 从文件开头尝试锁定一个字节，若已被占用则直接报错，不等待锁释放。
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            # 其他支持 fcntl 的系统使用非阻塞排他锁，两种方式都在文件关闭时释放锁。
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # 加锁失败时退出。主流程运行期间保持文件打开，使锁覆盖整个训练过程。
        except OSError:
            sys.exit("已经有训练进程运行，请查看现有日志。")
        main(root, args.smoke)
