"""读取 YOLO 多边形，保留原始划分，生成单通道的裂缝区域掩码。"""
# 用 Path 组织文件路径，CSV 保存样本清单，哈希值用来识别缓存版本。
from pathlib import Path
import csv
import hashlib
# JSON 保存各类标注的数量，Counter 在遍历时按标注类型累加。
import json
import os
from collections import Counter
# OpenCV 负责图像解码和多边形填充，NumPy 负责坐标与像素数组运算。
import cv2
import numpy as np

# 以脚本所在目录为基准定位数据集，也可通过环境变量 CRACK_DATA 指定其他位置。
BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CRACK_DATA", BASE.parent / "桥梁裂缝数据集"))
# 图像和标签统一到 384×384，按分辨率分开存放缓存，避免不同尺寸混用。
SIZE = 384
CACHE = BASE / "cache" / str(SIZE)
# 限制 OpenCV 的内部线程数，减少与训练进程争用 CPU 的情况。
cv2.setNumThreads(1)


# 每个标签文件对应一张照片，返回标注类型及可直接用于绘制的多边形顶点。
def parse(path):
    """框无法代表真实区域，整张含框的图像均排除，防止漏标。"""
    # 兼容带 BOM 的 UTF-8 文件，忽略空白行，保留每个实例各自的字段列表。
    lines = [s.split() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not lines:
        return "empty", []
    # 检测框的一行有类别和四个数值。只要出现框，就区分纯框与混合标注并排除整张图。
    if any(len(a) == 5 for a in lines):
        return ("box" if all(len(a) == 5 for a in lines) else "mixed"), []

    # 仅接受类别 0。每个多边形至少有三对坐标，加上类别后字段总数应为奇数。
    polygons = []
    for a in lines:
        if a[0] != "0" or len(a) < 7 or len(a) % 2 == 0:
            raise ValueError(path)
        # 将交替排列的横纵坐标还原成 N×2 数组，拒绝非有限值和超出 [0, 1] 的坐标。
        xy = np.array(a[1:], dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(xy).all() or xy.min() < 0 or xy.max() > 1:
            raise ValueError(path)
        # 归一化坐标 1 对应最后一个像素下标 383，四舍五入后转换为 OpenCV 所需的整数。
        polygons.append(np.rint(xy * (SIZE - 1)).astype(np.int32))
    return "polygon", polygons


# 扫描原始划分，分别收集可用记录、来源前缀所属集合及各类标注数量。
def scan():
    """同一文件名前缀的增强副本必须留在同一集合。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    groups, seen, stats = {}, {}, {}
    # 把掩码生成规则的版本写入指纹。规则改变时可更新此标记，让旧缓存失效。
    digest = hashlib.sha256(b"region-v1")
    with (CACHE / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "filename", "source_prefix", "type", "cache_index"])
        # 沿用原有训练、验证和测试划分，每个集合独立编号并统计筛选结果。
        for split in ("train", "valid", "test"):
            folder = DATA / split
            records, counts = [], Counter()
            # 按文件名排序以固定样本顺序，再用不含扩展名的文件名检查照片与标签能否一一配对。
            photos = sorted((folder / "images").glob("*.jpg"))
            labels = {p.stem: p for p in (folder / "labels").glob("*.txt")}
            if not photos or {p.stem for p in photos} != set(labels):
                raise RuntimeError(f"数据路径或图片与标签配对异常 {folder}")
            # 取 .rf. 前的文件名作为来源标识，首次出现时记录集合，后续只允许在同一集合出现。
            for img in photos:
                key = img.stem.split(".rf.")[0]
                if seen.setdefault(key, split) != split:
                    raise RuntimeError(f"跨集合的增强副本 {key}")
                # 先统计全部照片的标注类型，清单中只有通过筛选的样本才分配从 0 开始的缓存下标。
                label = labels[img.stem]
                kind, polygons = parse(label)
                counts[kind] += 1
                writer.writerow([split, img.name, key, kind, len(records) if polygons else ""])
                # 仅将有效的多边形样本加入缓存队列，并用文件名及图像、标签的修改时间更新指纹。
                if polygons:
                    records.append((img, polygons))
                    digest.update(f"{split}/{img.name}/{img.stat().st_mtime_ns}/{label.stat().st_mtime_ns}".encode())
            # 保存当前集合的记录与统计，立即输出计数，便于发现某类标注数量异常。
            groups[split], stats[split] = records, dict(counts)
            print(split, stats[split], flush=True)
    # 指纹随图像或标签的修改时间变化，避免复用失效缓存。
    (CACHE / "counts.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return groups, digest.hexdigest()


# 将一张照片及其多边形标注转换为训练缓存中的一条四通道记录。
def draw(record):
    """单独填充后取并集，避免交叠的裂缝出现空洞。"""
    img, polygons = record
    # 先按字节读取再解码，可处理含中文的路径。解码失败时给出具体文件名。
    bgr = cv2.imdecode(np.fromfile(img, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(img)
    # 缩放照片并把 OpenCV 的 BGR 通道顺序转为 RGB，掩码与照片使用相同的空间尺寸。
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    # 在同一张零值掩码上逐个填入前景值 1，重叠位置仍为 1。
    for pts in polygons:
        cv2.fillPoly(mask, [pts], 1)
    # 拒绝没有前景或背景的异常样本，随后按 RGB、掩码的顺序沿通道轴合并。
    if not 0 < mask.sum() < mask.size:
        raise ValueError(f"空或全满掩码 {img}")
    return np.dstack((rgb, mask))


# 缓存文件名包含集合名和指纹前缀，使同一批数据可在六组实验之间复用。
def prepare(records, split, fingerprint):
    """按图缓存 RGB 和二值标签。写完才替换正式文件。"""
    file = CACHE / f"{split}-{fingerprint[:16]}.npy"
    if not file.exists():
        # 在磁盘上创建形状为 N×H×W×4 的临时数组，逐张写入，避免一次性加载整套照片。
        tmp = file.with_suffix(".tmp")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                       shape=(len(records), SIZE, SIZE, 4))
        # 缓存顺序与清单中的下标一致，每完成 500 张就输出一次进度。
        for i, record in enumerate(records):
            arr[i] = draw(record)
            if (i + 1) % 500 == 0:
                print("cache", split, i + 1, flush=True)
        # 先把缓冲区写入磁盘并释放映射，再替换目标文件，最后以只读方式打开缓存。
        arr.flush()
        del arr
        tmp.replace(file)
    return np.load(file, mmap_mode="r")


# 固定抽样种子且不重复抽取，便于不同运行之间核对同一批训练样本。
def preview(arr):
    """生成两张各 25 个训练样本的标注轮廓图。"""
    indices = np.random.default_rng(42).choice(len(arr), 50, replace=False)
    # 每页放置 5×5 个缩略图，每个缩略图占 200×200 像素。
    for page, ids in enumerate(indices.reshape(2, 25)):
        sheet = np.empty((1000, 1000, 3), dtype=np.uint8)
        for i, idx in enumerate(ids):
            # 取出前三个颜色通道转回 BGR，再从第四个通道提取前景的外轮廓。
            item = arr[idx]
            bgr = cv2.cvtColor(item[:, :, :3], cv2.COLOR_RGB2BGR)
            contours, _ = cv2.findContours(item[:, :, 3].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # 将轮廓叠加在照片上，缩小后写入缓存下标，以便回查清单中的原图。
            cv2.drawContours(bgr, contours, -1, (20, 220, 255), 2)
            tile = cv2.resize(bgr, (200, 200))
            cv2.putText(tile, str(idx), (4, 18), 0, .5, (0, 255, 0), 1)
            # 用商和余数确定缩略图所在行列，拼好整页后编码为 JPEG 并写入缓存目录。
            r, c = divmod(i, 5)
            sheet[r*200:r*200+200, c*200:c*200+200] = tile
        cv2.imencode(".jpg", sheet)[1].tofile(CACHE / f"check_{page+1}.jpg")


# 独立执行时先检查全部划分，再逐个集合构建或读取对应的缓存。
if __name__ == "__main__":
    groups, stamp = scan()
    for split, records in groups.items():
        array = prepare(records, split, stamp)
        # 二值掩码的均值就是前景像素占比。仅为训练集导出轮廓预览。
        print(split, array.shape, "foreground fraction", array[..., 3].mean(), flush=True)
        if split == "train":
            preview(array)