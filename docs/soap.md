# SOAP 描述符与配置

ABFML 的 `soap` 模型使用 SOAP 功率谱描述局部原子环境，再用按中心元素区分的神经网络拟合原子能量。SOAP 的定义见 [Bartók、Kondor 与 Csányi](https://doi.org/10.1103/PhysRevB.87.184115)。

实现使用 CSR 近邻位移构造各元素的高斯密度，按邻居中心距离乘以平滑截断权重 `(1 - (r / cutoff)^2)^3`（截断外为零）。中心原子自身不加入密度。径向函数由高斯基正交化得到，在缩放距离上对整个径向区间积分。使用实球谐并解析计算高斯投影，对每个角动量通道沿磁量子数求和得到旋转不变的功率谱。特征数为 `(l_max + 1) × K × (K + 1) / 2`，其中 `K = 元素数 × n_max`。不同库的径向基、中心权重和特征排列可能不同。

| `model.descriptor` 字段 | 含义 | 默认值 |
| --- | --- | --- |
| `cutoff` | 邻居截断半径，单位 Å | 必填 |
| `sigma` | 邻居高斯宽度，单位 Å | 0.5 |
| `n_max` | 每个元素的径向基数量，1–12 | 4 |
| `l_max` | 最大角动量阶数，0–8，包含该阶 | 3 |
| `normalize` | 对每个原子功率谱做 L2 归一化。默认保留密度幅值 | false |

拟合网络在 `model.fitting` 中配置。输出包括能量、原子能量、力和 virial，并可通过 `properties["descriptors"]` 访问功率谱。几何导数和力损失反向传播使用 PyTorch 自动微分。

从项目根目录使用自带 Cu 数据运行。

```bash
abfml train examples/soap/input.json --epochs 1
abfml check examples/soap/results/model.pt
```

保存的模型可通过现有 ASE 计算器加载。LAMMPS 可通过 `pair_style abfml` 加载同一模型文件，其内嵌 Python 环境需使用包含 SOAP 注册的 ABFML 版本。
