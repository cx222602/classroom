import cv2
from ultralytics import YOLO
from collections import Counter

# 1. 加载模型
model = YOLO("runs/detect/train/weights/best.pt")  # 换成你训练好的权重

# 2. 打开视频
video_path = "E:\cx222\Videos\math\sjj1.mp4"
cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))  # 帧率
frames_per_segment = fps * 30  # 每 30 秒对应多少帧
frame_count = 0

segment_results = []

all_labels = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # 3. 每隔N帧做一次检测（减少计算压力，可选）
    if frame_count % int(fps) == 0:  # 每秒检测一次
        results = model(frame, verbose=False)
        for r in results:
            labels = r.names
            for cls_id in r.boxes.cls:
                all_labels.append(labels[int(cls_id)])

    # 4. 每30秒统计一次
    if frame_count % frames_per_segment == 0:
        counter = Counter(all_labels)
        total_boxes = sum(counter.values())

        print(f"\n⏱ 时间: {frame_count//fps} 秒")
        print("类别统计:", counter)
        print("总框数:", total_boxes)

        # 5. 活跃度判断逻辑
        if total_boxes > 20:
            conclusion = "课堂非常活跃"
        elif 10 <= total_boxes <= 20:
            conclusion = "课堂正常"
        elif 1 <= total_boxes < 10:
            conclusion = "课堂不活跃/人数少"
        else:
            conclusion = "无人或检测失败"

        print("判断结果:", conclusion)

        segment_results.append((frame_count//fps, counter, conclusion))

        # 清空，进入下一段统计
        all_labels = []

cap.release()
print("\n最终结果:", segment_results)
