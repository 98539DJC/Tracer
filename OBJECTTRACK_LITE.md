# ObjectTrack Lite · 对象级时空轨迹

这一分支在 Tracer 主线旁提供独立的离线重排模块。沿用主线的训练入口时不会自动开启重排。这里记录的是 first22 + search21 精简版，历史 original16 的描述分数不适用于这版。

## 数据流

1. [首帧分组](tools/object_first_frame.py)使用二维旋转位置编码和一个同组概率矩阵。对角线提供种子分数，每行预测该种子的成员。通过重叠抑制和互斥分配保留最多 12 个前景组，未分配的有效格属于背景。
2. [对象追踪](tools/object_trajectory_search.py)继承[对应关系计算](tools/object_trajectory_tracker.py)。每组维护一个状态和一个搜索中心。首帧框平移到预测中心，四边各扩 9 格。结合外观、首帧和上一帧的对应关系估计成员概率。注意力更新状态并预测下一步位移。
3. [重排](tools/object_reorder.py)先在局部窗口内竞争，必要时用全帧剩余位置补足各组的首帧数量。匈牙利算法按坐标平方距离为组内槽位配对。补边不动，背景保留能原位保留的位置。每帧的 729 个原始特征均恰好出现一次。聚合状态只用于追踪。

## 从对齐缓存调用

依赖 PyTorch、NumPy 和 SciPy。以下输入使用相同的帧索引和逐行排列的 27×27 网格。X 为 [B,16,729,2304]，拼接 SigLIP 倒数第二层归一化特征和第 9、17、23 层归一化后投影得到的特征。lab 为 [B,16,729,6]，每格的 OpenCV Lab 均值和标准差减去 [124,128,128,20,8,8] 后除以 [56,21,21,30,14,14]。valid 为 [B,729] 布尔有效区域。raw 为同批次原始 [B,16,729,1152] 描述特征。

~~~python
import torch
from tools.object_first_frame import FirstFrameGroups
from tools.object_trajectory_search import SearchTracker
from tools.object_reorder import route, reorder

first = FirstFrameGroups().cuda().eval()
tracker = SearchTracker(domain="box", radius=9, relative=True).cuda().eval()
first.load_state_dict(torch.load("maskA.pt", map_location="cpu", weights_only=True))
tracker.load_state_dict(torch.load("marginnine.pt", map_location="cpu", weights_only=True))
with torch.autocast("cuda", dtype=torch.bfloat16):
    order = route(first, tracker, X.cuda(), lab.cuda(), valid.cuda())
tokens = reorder(raw, order)
~~~

可离线缓存 order，训练时按视频 ID 和完整有序帧索引取回。将 tokens 直接交给 STC，跳过原时间追踪路径。训练使用 feat32 中选出的 16 帧，评测使用 feat16。每种采样都要单独计算排列。

## 训练与检查

[训练损失与增强](tools/object_losses.py)提供两个独立目标。输入字典含 X、lab、ok（valid）、mask [B,G,16,729]、fg 和 ids [B,G]、actors [B,A,729]，A ≥ G。参考掩码仅用于监督。两模型分别从头训练，AdamW、权重衰减 0.04、预热 55 步后余弦衰减、梯度范数上限 1。

| 模块 | seed | batch | 峰值学习率 | 总步数 | 选用步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| maskA | 15572 | 16 | 0.00045 | 5625 | 3000 |
| marginnine | 20201 | 6 | 0.001 | 2400 | 2200 |

此快照包含模型、训练目标、离线排列和测试。需另备缓存、压缩矩阵和权重。服务器数据加载、训练调度和描述训练脚本未打包。可在仓库根目录用合成数据运行 CPU 检查。

~~~sh
python -m unittest tools.test_object_first_frame tools.test_object_trajectory_search tools.test_object_reorder
~~~
