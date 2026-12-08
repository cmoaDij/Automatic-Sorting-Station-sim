# 原始资料索引

以下为原项目中的文件位置。插图与轨迹图随本包提供。

<a id="source-01"></a>

1. 手眼约定

   `V4/HandEye_Calibration.md`

<a id="source-02"></a>

2. 槽位接近配置、独立槽位接近

   `V4/config/slot_approach.yaml`

<a id="source-03"></a>

3. 坐标与偏移实现、槽位开度校验

   `V4/src/wrist_tube_sorter/workflow/slot_approach_common.py`

<a id="source-04"></a>

4. 当前米制双盒几何

   `V4/data/geometry/dual_aruco/rack_geometry_m.json`

<a id="source-05"></a>

5. 盒 1 毫米源数据

   `V4/data/geometry/dual_aruco/box1_geometry_mm.json`

<a id="source-06"></a>

6. 盒 2 毫米源数据

   `V4/data/geometry/dual_aruco/box2_geometry_mm.json`

<a id="source-07"></a>

7. −37 mm 实验配置

   `V4/config/run_profile_zminus37.yaml`

<a id="source-08"></a>

8. 同步反馈与原图索引

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/observation_1/sample.json`

<a id="source-09"></a>

9. 正常组双码解

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/rack_pose.json`

<a id="source-10"></a>

10. 受阻组双码解

   `V4/output/insertion_torque/blocked/20261118_205802_319877/preparation/rack_pose.json`

<a id="source-11"></a>

11. 单码解

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/slot_projection_pose.json`

<a id="source-12"></a>

12. 对准反馈

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/aligned_pose.json`

<a id="source-13"></a>

13. 第 1 次试插起点

   `V4/output/insertion_torque/normal/20261118_214102_115295/attempts/attempt_001/accepted_xy.json`

<a id="source-14"></a>

14. V4 主配置、主配置

   `V4/config/run_profile.yaml`

<a id="source-15"></a>

15. Piper X 带夹爪 URDF、URDF 关节及惯量

   `Piper_Project/QuestArmTeleop/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_with_gripper_description.urdf`

<a id="source-16"></a>

16. 网格目录

   `Piper_Project/QuestArmTeleop/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/meshes/`

<a id="source-17"></a>

17. V4 FK

   `V4/src/wrist_tube_sorter/transport/model.py`

<a id="source-18"></a>

18. 扫码 J6 实验

   `V4/docs/scan_j6_range_inspection.md`

<a id="source-19"></a>

19. 夹爪置零记录

   `V4/output/gripper_zero_calibration/20261118_205741_404456/report.json`

<a id="source-20"></a>

20. 夹爪驱动

   `V4/src/wrist_tube_sorter/hardware/piper_driver.py`

<a id="source-21"></a>

21. RGB 内参原始记录

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/observation_1/camera_intrinsics.json`

<a id="source-22"></a>

22. 曝光驱动

   `V4/src/wrist_tube_sorter/hardware/realsense_driver.py`

<a id="source-23"></a>

23. 短曝光记录说明

   `V4/docs/exposure_capture.md`

<a id="source-24"></a>

24. 圆点板配置

   `V4/config/handeye_target.yaml`

<a id="source-25"></a>

25. 手眼 r02 矩阵

   `V4/data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json`

<a id="source-26"></a>

26. 标定汇总

   `V4/data/calibration/handeye_wrist_d435_20261015_circles_session_01_summary_r02.json`

<a id="source-27"></a>

27. 布局判定盒 1

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/occupancy/box1/occupancy.json`

<a id="source-28"></a>

28. 布局判定盒 2

   `V4/output/insertion_torque/normal/20261118_214102_115295/preparation/occupancy/box2/occupancy.json`

<a id="source-29"></a>

29. 夹爪中心原档

   `V4/data/calibration/image_servo/gripper_center/20261017_133452_733008_gripper_center.json`

<a id="source-30"></a>

30. 放置视差原档

   `V4/data/calibration/image_servo/placement_parallax/20261019_171528_630994_box2_H2_placement_parallax.json`

<a id="source-31"></a>

31. 抓取视差原档

   `V4/data/calibration/image_servo/grasp_parallax/20261021_111411_024864_box1_F4_grasp_parallax.json`

<a id="source-32"></a>

32. 当前内圈重算逻辑

   `V4/src/wrist_tube_sorter/workflow/grasp_reference.py`

<a id="source-33"></a>

33. 当前两观察位配置

   `V4/config/observation2_cycle.yaml`

<a id="source-34"></a>

34. 抓取配置

   `V4/config/grasp_only.yaml`

<a id="source-35"></a>

35. GUI 跟踪选择

   `V4/src/wrist_tube_sorter/interface/cycle_gui.py`

<a id="source-36"></a>

36. G7 实机报告

   `V4/output/runs/episodes/20261026_184019_479229_box1_G7_to_box2_C5/attempts/attempt_001/run_report.json`

<a id="source-37"></a>

37. 插入采集配置、插入示教 YAML

   `V4/config/insertion_teaching.yaml`

<a id="source-38"></a>

38. 旧力矩试验

   `V4/docs/torque_test.md`

<a id="source-39"></a>

39. 观察位 1

   `V4/data/current_observation_pose.json`

<a id="source-40"></a>

40. 观察位 2

   `V4/data/grasp_observation_2.json`

<a id="source-41"></a>

41. 扫码关节快照

   `V4/data/scan_poses/scan_pose_20261026_184415.json`

<a id="source-42"></a>

42. 插入协议

   `V4/docs/insertion_teaching.md`

<a id="source-43"></a>

43. 11-18 21:41 正常组

   `V4/output/insertion_torque/normal/20261118_214102_115295/session.json`

<a id="source-44"></a>

44. 11-18 20:58 受阻组

   `V4/output/insertion_torque/blocked/20261118_205802_319877/session.json`

<a id="source-45"></a>

45. 11-18 20:19 混合协议会话

   `V4/output/insertion_torque/both/20261118_201922_654998/session.json`

<a id="source-46"></a>

46. 逐次试验与校验值

   `V4/output/insertion_torque_analysis/gripper_trend_20261120_160001_331044/manifest.csv`

<a id="source-47"></a>

47. 采样字段约定

   `V4/src/wrist_tube_sorter/recording/motor_telemetry.py`

<a id="source-48"></a>

48. 双信号离线复核

   `V4/output/insertion_torque_analysis/signal_test_integration_20261120_161557_895479/verification.json`

<a id="source-49"></a>

49. 下降实验协议

   `V4/docs/vertical_descent_comparison.md`

<a id="source-50"></a>

50. 分析汇总与原始目录

   `V4/output/vertical_comparison_analysis/methods_1_2_4_5_6_20261117_230323_389342/README.md`

<a id="source-51"></a>

51. 现有模拟后端

   `V4/src/wrist_tube_sorter/hardware/simulation.py`

<a id="source-52"></a>

52. 当前工具参数存档

   `V4/data/tool_profiles.json`
