# 智航 UAV

[English](README.en.md)

面向三架垂直起降无人机的 ROS Noetic 仿真工作空间。系统在 PX4、MAVROS 和 Gazebo/XTDrone 环境中执行区域搜索、视觉定位、多机观测融合和返航降落。相机图像可送到远端 GPU，由八类别 ONNX 检测器推理。

## 系统架构

![任务、感知与定位流程](docs/architecture.svg)

每架飞机独立执行航线任务。感知端保留各相机的最新帧，将检测结果与插值后的飞机位姿按时间对齐，再通过视线与水平地面的交点估算目标位置。融合模块按类别关联静态目标，并使用恒速卡尔曼滤波跟踪运动目标。

## 构建与运行

使用 Ubuntu 20.04、ROS Noetic 和比赛提供的 PX4/XTDrone/Gazebo 仿真环境。在工作空间根目录执行：

```bash
source /opt/ros/noetic/setup.bash
catkin init
catkin config --extend /opt/ros/noetic
catkin build --no-status --summarize -j2
source devel/setup.bash
```

实测配置使用 Windows 远端 GPU。模型部署、启动顺序和退出步骤见[正式启动流程](deploy/正式启动流程.md)与[软件使用说明](reports/04_软件使用说明.md)。

## 仿真记录

![单次仿真的全局态势图，含六个静态目标和两类动态目标的端点](reports/态势图/full_situation_map.png)

图中圆圈和方块分别表示动态目标的起点和终点。SUV 连线来自低置信度候选，不能作为有效轨迹。

记录场次 `20260815T120025Z` 确认了 6 个静态目标，定位误差中位数为 2.77 m，P90 为 6.86 m。三架飞机均完成降落并解除武装。该场次未通过整体验收：记录流程触及磁盘预留阈值，离线评估未获得可靠的 SUV 轨迹。以上数字来自单次仿真。

[最终成果报告](reports/最终成果报告.md) · [离线评估数据](evidence/离线核验/report.json) · [运行清单](evidence/run_manifest.json)

## 目录与测试

| 路径 | 内容 |
| --- | --- |
| [src](src/) | 任务控制、机群管理、感知、定位与融合 |
| [upper_host_cuda](upper_host_cuda/) | Windows 推理服务及模型 |
| [scripts](scripts/) 与 [deploy](deploy/) | 任务启动与仿真环境部署 |
| [tools](tools/) | 离线评估、航线分析与测试工具 |
| [evidence](evidence/) 与 [reports](reports/) | 实验记录、指标和中文报告 |

在已构建的工作空间中运行融合模块测试：

```bash
catkin test zhihang_target_fusion --no-status
catkin_test_results build/zhihang_target_fusion
```

软件包清单标注为 Proprietary。第三方依赖沿用各自的许可。
