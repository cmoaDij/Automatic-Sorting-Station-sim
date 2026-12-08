试管分拣工作站场景分享包

在 Isaac Sim 5.1 中打开
1. 解压整个 ZIP，保留 01、02、03 和 assets 目录的相对位置。
2. 在 Isaac Sim 中用 File > Open 打开下表中的 .usda 文件。
3. 打开后可以查看模型、关节、碰撞体和相机。Play 会推进物理仿真。机械臂执行自动任务时需要另外加载相应的控制脚本、轨迹或策略。

入口
- 01-vial-placement/automatic_sorting_station.usda
  试管插放版，原高试管、原支座和新隔板。附同目录的 V4 几何标定 JSON。
- 02-v31-open/automatic_sorting_station_open.usda
  v3.1 支座开盖版，适合检查左右支座、盒内隔板和试管。共 115 支试管，红盒 62 支、黄盒 53 支。
- 03-red-box-transport/red_box_white_table_fill.usda
  红盒白桌搬运版，带抓取区域补光。红盒空载，两台 Piper-X 中的 RobotOpposite 用于单臂搬运。53 支试管在黄盒。
- 03-red-box-transport/red_box_white_table.usda
  同一搬运场景的无补光版本。
- assets/baseline/dual_piper_revision_04/automatic_sorting_station.usda
  Piper 仓库默认双臂场景，可用于对照。

与仓库默认场景相比
- 本地 origin/main 的基线提交为 0070924dbffd976bf3e3eddeaaddfea1a5f03275，默认入口是 dual_piper_revision_04。场景资产依赖 CAD rev06。
- 试管插放版把槽底和原高试管下移 18 mm。原高试管约 40.03 mm，瓶顶低于盒口约 2.88 mm。曾测试 22 mm 短试管，随后恢复原高。V4 标定包含 −18 mm 的释放高度补偿。
- 用 STEP 导入的 10×10 CAD 隔板替换手工隔条。隔板尺寸 125 × 125 × 30 mm、壁厚 0.45 mm、孔净宽约 12.095 mm，隔板顶面低于盒口 18 mm。
- v3.1 开盖版和搬运版使用左右固定支座 CAD，两个支座的开口都朝世界坐标 +Y，即 RobotOpposite 一侧。盒底承托面从 783 mm 升到 843 mm。开盖版整体随之抬高 60 mm。
- 红盒搬运版增加带碰撞的白色转运桌（台面 Z = 850 mm）。红盒的隔板使用独立薄壁碰撞体，红盒组件质量随隔板更新至约 140 g。补光版额外加入 RedBoxGraspFill。

包内含可编辑场景、USD 模型及纹理依赖、Piper-X 与 D435 的许可文件。控制脚本、策略权重和采集数据需单独交付。打开包内场景无需原工作区的文件。
