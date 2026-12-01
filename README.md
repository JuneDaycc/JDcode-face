# 人脸识别

基于 PyTorch 的「人脸检测 → 关键点/姿态分析 → 特征比对」完整链路 Demo，摄像头实时识别画面中的人脸并与人脸底库匹配。

## 流程

1. YOLOv5 人脸检测，输出人脸框；
2. 多任务网络输出性别、年龄、关键点，姿态网络估计欧拉角，辅助人脸矫正；
3. InsightFace 提取人脸特征，与 FaceBank 底库比对，输出姓名与相似度距离；
4. 仅当人脸进入画面中央识别区域（IoU 阈值判定）后才触发识别；
5. 侧边显示对齐人脸，底部展示模拟商品栏，结果可录制为视频。

## 目录结构

```
main.py                  # 入口：加载配置并启动应用
applications/            # 刷脸支付主流程
components/
  face_detect/           # YOLOv3 人脸检测
  face_detect_V5/        # YOLOv5 人脸检测
  face_euler_angle/      # 欧拉角（姿态）估计
  face_multi_task/       # 性别/年龄/关键点多任务
  insight_face/          # 人脸特征提取与比对
lib/facepay_lib/         # 配置、业务逻辑、商品图、底库构建工具
```

## 效果展示

| 多任务分析（性别/年龄/关键点） | 姿态估计（欧拉角） | 人脸比对 |
| --- | --- | --- |
| ![多任务](images/multitask.jpg) | ![姿态](images/euler.jpg) | ![比对](images/verify.jpg) |

## 运行

```bash
pip install torch torchvision opencv-python numpy
python main.py
```

`video_path=0` 使用默认摄像头，可改为视频文件路径。
