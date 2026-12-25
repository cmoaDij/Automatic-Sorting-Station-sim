# V9 窄口长夹指 · 单材料 PLA

两只夹指直接夹持带红盖的模型管。**J1、J2 各制作一件，保留两个独立对象。** 内侧工作面与指体一体成形，无粘贴、嵌件或另装软垫。安装补偿方向相反，不可镜像互换。此目录的检查覆盖两只 10 × 10 料架，仓库原 V5 的默认范围和控制逻辑保持不变。

![V9 夹指与参考管盖](figures/spread.png)

| 文件 | 用途 |
| --- | --- |
| [J1 STEP](parts/hard/V9_J1.step) · [J2 STEP](parts/hard/V9_J2.step) | 两件的安装端、内侧工作面与按压平面 |
| [双件通用 3MF](parts/hard/V9_J1_J2.3mf) | 两个独立物体，单位 mm，按原朝向和 100% 比例 |
| [J1 STL](parts/hard/V9_J1.stl) · [J2 STL](parts/hard/V9_J2.stl) | 单件网格 |
| [五页试制图](V9_drawing.pdf) · [设计参数](design.json) | 深度、通径、孔距、静力和首件复核，A4 末页附 50 mm 标尺 |
| [装配检查 STEP](parts/review/) | 进孔、空载夹持目标和空爪全闭三个姿态，仅用于检查装配 |
| [文件摘要](results/design_sha256.json) | 同一版几何、图纸和主要验证输入的 SHA256 |

图中红色管盖用于对位，颜色用于区分表面。P2S 试切片工程留在本地，仓库提供通用 3MF。试切片条件为 0.4 mm 喷嘴，Generic PLA，首层 0.20 mm，后续 0.08 mm，6 道墙，顶 12 层，底 8 层，65% 填充，自动树状支撑。打印后要先检查工作面残料和孔口。未打印或进行实体夹持试验。

## 伸入与闭合

- 原安装端每指四孔，孔径 2.40 mm，孔距 8 × 12 mm。相同抓取基准下，指尖从盖顶以下 9.15 mm 延长至 14.35 mm，越过红盖 1.25 mm。下段承力面从 5.70 到 13.93 mm，其中有 0.78 mm 覆盖直管身。尖端到隔板名义余量 **0.65 mm**，不要将加长量再叠加到下探深度。
- 每指工作端内移 1.20 mm，原进孔量 4.40 mm 将干涉管盖。模型使用滑块合计 6.80 mm 进入、5.40 mm 夹持，保留 1.40 mm 闭合行程，仅在偏置按压时抬升按压基准 5.20 mm。居中下降的最小单侧余量约 0.19 mm。不同管径、装配错位和成形误差都会改变余量。
- [空爪截面](results/aperture.csv)中，滑块合计 0.00 mm 时最近指间距 0.30 mm。取 0.07 mm 作比较时，最近距离 0.37 mm，盖顶下 8.00 和 13.35 mm 的居中通径分别为 8.542 和 7.865 mm。带管时应提前接触。详见[初触区间](results/first_touch.csv)和[三轴角点余量](results/entry_offsets.csv)。目标量、滑块读数、实物间距和夹持力须分别标定。这里的数值均非设备指令。

![空爪截面](figures/aperture.png)

## 满架各区域提离

MuJoCo 3.17.0，动力学 1,920 Hz，控制 120 Hz。使用已知源孔，每次重置为 200 支自由管，提起 36 mm 后保持 0.5 秒。标称硬面摩擦系数假设为 0.3655。每侧最低法向载荷要求为 0.028 N，相对漂移上限为 0.40 mm。

| 区域 | A 架 | B 架 | 两架合计 |
| --- | --- | --- | --- |
| 四角 | 4 / 4 | 4 / 4 | 8 / 8 |
| 去角边缘 | 32 / 32 | 32 / 32 | 64 / 64 |
| 内部 | 64 / 64 | 64 / 64 | 128 / 128 |
| 提离并保持 | 100 / 100 | 100 / 100 | 200 / 200 |

[满载逐孔结果](results/loaded.csv)中，最低单侧法向载荷为 4.724 N，最大相对漂移为 0.00875 mm，求解器警告为 0。位置已知时的一次全孔覆盖不代表视觉定位、实际打印或长期成功率。另行测试的较大水平偏差会使试管触及隔板且触发停止。

![逐孔最大相对漂移](figures/loaded.png)

## 下发零目标时的提离和回放

闭得更窄可以提早接触试管。带管时滑块会提前停止，反馈接近零并非夹持稳定的判据。以下数字来自工作站的两个独立滑块，实物联动方式和传感器换算尚未验证。

| 零目标下的提离 | 保持通过 | 闭合时滑块合计中位数 |
| --- | --- | --- |
| 原高度 | 200 / 200 | 5.819 mm |
| 抬高 2.20 mm | 200 / 200 | 6.186 mm |
| 抬高 5.20 mm | 200 / 200 | 5.775 mm |

[逐孔结果](results/zero.csv)中，抬高仅用来模拟夹得过浅。对照的旧裸指在抬高 5.20 mm 时，200 孔均无接触。不能反推现场发生了同样的高度偏差。末档未另提取下段接触中心和最深点。

![闭合目标和实到位置](figures/zero.png)

在另行设置的 199 管场景中，每向选 100 条路线，源孔和目标孔各覆盖一遍。闭抓时的模拟宽度与载荷逐单配对相同。两组都已提起并到达目标上方，差别出现在对位与插入。

| 目标时序 | 提离 | 搬运到位后管底到孔心距离 | 整单通过 |
| --- | --- | --- | --- |
| [持续零目标](results/zero_transfer.csv) | 200 / 200 | 2.572 至 2.580 mm | 0 / 200 |
| [提离后恢复常规目标](results/staged_transfer.csv) | 200 / 200 | 最大 0.00682 mm 以内 | 200 / 200 |

持续零目标时，两侧驱动在搬运中可同时达到力限，[两指中点](results/centre_brake.csv)相对安装基准偏移。入孔时 180 次触及邻管，20 次与外框发生干涉，全部保留为失败。分段试验仅利用提离 36 mm 后原有 0.5 秒停留恢复模型常规目标，未改路径、时长、力限或终检要求。上述时序用于解释仿真现象，未用于硬件。

![相同路线的两指中点](figures/centre.png)

[刚体接触统计](results/contact_zones.csv)显示，原高度提离保持时，直管身承担的平均法向力份额在常规目标下为 27.3%，零目标下为 25.4%。抬高 2.20 mm 的零目标组已失去管身接触。计入夹指弯曲后，静力结果中直管身仍有[细小间隙](results/shaft_clearance.csv)。**几何覆盖管身不保证实物在管身处有载荷。**

![刚体和静力计算的差异](figures/force_share.png)

## 结构与成形误差

[结构复算](src/structural.py)使用两档四面体网格，固定安装端。均匀各向同性假设取弹性模量 2 GPa 和泊松比 0.36。细网格下，3 N 单趾侧载时两指中较大的挠度为 1.194 mm。6 N 由下段一处承担时，计算峰值应力为 59.18 MPa。峰值依赖网格和载荷位置，未测层间强度、冲击、疲劳和蠕变。不能据此给出实物额定载荷。

将内侧工作面分段，按面积加权计算柔度。对固定居中的模型管求只能受压的接触力。各指四个成形面分别取法向负偏差、零或正偏差，形成 81 种组合。每只分别算 1.5、2、2.5 和 3 GPa 四种弹性模量。偏差幅度 0.10 mm 时，取原高度、抬高 1.10 和 2.20 mm，各高度和网格均有 648 / 648 个组合保持单指两侧有力。该指标不要求管身受力，也不能换算为抓取成功率。

[受限滑块平衡](results/static_stop.csv)与[计入上部实体的复算](results/upper.csv)单独提供。后一组在两档网格、两只夹指、三档高度、四档弹性模量和两种闭合目标下共 96 例，上部实体均未先承力。2 GPa 细网格、原高度、零目标下，两侧按模型各限力 6 N，受力中心在盖顶以下 10.52 至 10.53 mm，主要载荷落在红盖上。首件需核实管身印迹、偏载、提起滑移及张开后释放。

## 离线复核

在仓库的 `V9` 目录运行。使用 Python 3.12，按模块隔离依赖。无需设备账号或摄像头。

```sh
python src/audit.py
uv run --isolated --python 3.12 --with-requirements requirements-cad.txt -- python src/design.py
uv run --isolated --python 3.12 --with-requirements requirements-cad.txt -- python src/plate.py
uv run --isolated --python 3.12 --with-requirements requirements-fea.txt -- python src/structural.py
uv run --isolated --python 3.12 --with-requirements requirements-fea.txt -- python src/static_stop.py
uv run --isolated --python 3.12 --with-requirements requirements-fea.txt -- python src/passive.py
python src/check_elastic.py
uv run --isolated --python 3.12 --with-requirements requirements-sim.txt -- python src/pickup.py AA1 AJ10 BF5
uv run --isolated --python 3.12 --with-requirements requirements-sim.txt -- python src/pickup.py --all --workers 1
python src/audit.py --replay
uv run --isolated --python 3.12 --with-requirements requirements-sim.txt -- python src/zero.py --all
python src/zero.py --audit
```

- `design.py` 保留本次发布的 STEP 安装端，重建工作端并做双向布尔差，默认输出到 `work/rebuild/`。仅尺寸研究使用 `--extra-mm`，新几何不会替换冻结模型。`plate.py` 用 lib3mf 严格回读通用双件排版。
- `check_elastic.py` 比较新生成的四次网格结果、分段接触解和受力平衡。CSV 的计数和物理量与发布文件逐项核对。不同系统的网格生成与浮点求解可能存在差异。
- `pickup.py` 使用公开工作站和本次发布的碰撞几何，每次重置为 200 支自由管。首字母为架号，行号 A B C D E F G H J K，列号 1 至 10。脚本中的 `pad` 是原工作站接触测力通道名，V9 的通道绑定一体式硬指斜面。运行结果写到 `work/loaded.csv`。
- `zero.py` 只在仿真中将抓取目标改为 0，保留原有受力与碰撞检查。对原高度、抬升 2.20 mm 和 5.20 mm 分别复算 200 孔。两档抬升仅用于构造浅夹条件。未指定 `--all` 时每档测 3 孔。
- 这里发布设计、校核代码、碰撞数据与脱敏结果。未提交现场配置、设备控制代码、原始工位记录、视觉权重或可执行打印文件。
