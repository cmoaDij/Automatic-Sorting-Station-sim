# V9 一体式 PLA 加长夹指

每个夹指为一个实心 CAD 零件，承力面和导向面都与指体连成一体。打印只需一种 PLA。J1 和 J2 的安装补偿方向相反，**各做一件，不可镜像代替**。本分支保留仓库原有 V5 目录，在 V9 目录内独立验证两个 10 × 10 试管架。V5 的默认任务和控制代码保持原样。

![V9 双指和参考管盖](figures/spread.png)

## 试制文件

| 文件 | 用途 |
| --- | --- |
| [双件通用 3MF](parts/hard/V9_J1_J2.3mf) | 一盘两个独立对象，单位 mm。切片时选择自己的机型和 PLA 预设 |
| [J1 STEP](parts/hard/V9_J1.step) · [J2 STEP](parts/hard/V9_J2.step) | 安装、尺寸检查和加工的依据 |
| [J1 STL](parts/hard/V9_J1.stl) · [J2 STL](parts/hard/V9_J2.stl) | 单件网格，按 100% 导入 |
| [四页试制图](V9_drawing.pdf) | 深度剖面、安装孔距、挠度与首件检查，末页有 50 mm 校验线 |
| [装配检查 STEP](parts/review/) | 展开、空载夹持位置和全闭合三种姿态。仅用于检查，禁止整套打印 |

图中青色表示下段承力面，橙色表示上段导向面。红色管盖只作位置参考。试制图里的 P2S 工程保留在本地，仓库提供中性 3MF，无设备配置或 G-code。试切片条件为 P2S、0.4 mm 喷嘴、Generic PLA、0.16 mm 层高、6 道墙、65% 填充和自动树状支撑。移除支撑后检查承力面、引导斜面、按压面和安装孔。

## 改动和边界

- 维持原安装孔组和抓取基准。四孔直径 2.40 mm，中心距 8 × 12 mm。工作端加长 2.20 mm，指尖伸至盖顶下 11.35 mm，名义位置距隔板上缘 3.65 mm。
- 四个下段承力面沿锥度收放，有效高度 4.00 mm，覆盖盖顶以下 6.50 至 10.50 mm。上段留导向余量。居中对位时进孔最小单侧名义间隙约 0.275 mm。
- [尺寸参数](design.json) 的滑块位移和指间净距是两个不同量。模型仅在偏置按压时将高度参考抬高 2.20 mm。不能将仿真位移作为真机指令，也不能沿用未复核的旧按压高度。
- 结构校核为各向同性近似。尖端在单侧 3 N 横向工况下的最大挠度从 0.284 mm 增至 0.462 mm。硬接触对尺寸差敏感，首件需用实物检查双侧接触、插入余量和释放。未执行打印、硬件部署或实机抓取。

## 离线复核

使用 Python 3.12，从仓库的 `V9` 目录运行。以下命令用 uv 隔离 CAD 和仿真依赖。

```sh
uv run --isolated --python 3.12 --with-requirements requirements-cad.txt -- python src/design.py
uv run --isolated --python 3.12 --with-requirements requirements-cad.txt -- python src/plate.py
uv run --isolated --python 3.12 --with-requirements requirements-fea.txt -- python src/structural.py
uv run --isolated --python 3.12 --with-requirements requirements-sim.txt -- python src/pickup.py AA1 BK8 BF5
uv run --isolated --python 3.12 --with-requirements requirements-sim.txt -- python src/pickup.py --all --workers 1
```

`design.py` 以本版 STEP 保留安装端，重建一体式夹持面和加长端，再回读 STEP 做双向布尔差。默认输出在 `work/rebuild/`。`--extra-mm` 只用于尺寸研究，结果存入 `work/study/`，不会更新已验证的模型。通用排版由 `plate.py` 重建并通过 lib3mf 严格回读。

`pickup.py` 使用仓库公开的工作站模型和本次的刚性碰撞几何，每次重置为 200 支试管。行标为 A B C D E F G H J K，列号为 1 到 10，地址第一位为架号。全架结果写入 `work/loaded.csv`。提起约 36 mm 并保持 0.5 s，逐帧按已有判据检查双侧法向力与相对漂移。代码中的 `pad` 是工作站旧接触通道名称，V9 不包含软垫或弹性夹层。此复核不使用视觉权重，也不操作设备。

## 侧向挠度与成形偏差

[结构计算](src/structural.py) 用 STEP 重划两档四面体网格。安装端固定，假设均匀各向同性，取弹性模量 2 GPa、泊松比 0.36。较细网格的单趾横向载荷为 3 N，J1 与 J2 尖端挠度分别为 0.462、0.450 mm，峰值应力取二者最大为 15.82 MPa。峰值依赖网格和施力方式。未计打印层间强度、蠕变和疲劳。

计算夹持时再将斜面分为窄条带，求出每条带的柔度，对固定居中的锥形管盖求解只能受压的接触力。对每个夹指的四个面独立给定负、零、正法向误差，四档弹性模量为 1.5、2、2.5 和 3 GPa。每个高度和误差幅度有 2 × 4 × 81 = 648 组。下表统计同一只夹指内两侧均有法向力的组合数。

| 径向误差幅度 | 标称高度 | 夹指偏高 1.10 mm | 夹指偏高 2.20 mm |
| --- | --- | --- | --- |
| ±0.05 mm | 648 / 648 | 648 / 648 | 648 / 648 |
| ±0.10 mm | 600 / 648 | 500 / 648 | 360 / 648 |

[细网格结果](results/fea/strip_1.4_0.35.csv) · [粗网格结果](results/fea/strip_1.0_0.5.csv) · [各载荷工况](results/fea/)

当误差为 ±0.10 mm 时，粗网格在标称高度有 570 组两侧受力。对网格敏感的计数只能用于识别薄弱处。实际概率取决于加工偏差分布、摩擦和管盖形变。
