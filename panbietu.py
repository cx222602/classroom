from ultralytics import YOLO
from collections import Counter

model = YOLO("runs/detect/train/weights/best.pt")

#输入图片
results = model("E:\cx222\Pictures\教室5.jpg")[0] 
# 遍历每个检测框
for box in results.boxes:
    cls_id = int(box.cls)             # 类别ID
    cls_name = model.names[cls_id]    # 类别名字
    conf = float(box.conf)            # 置信度

#总的类别
labels = {'On the seat', 'On-stage interaction', 'answer', 'discuss', 'stand', 'talk', 'teach', 'teacher'}
counter = Counter(labels)
#总框数
total_boxes = sum(counter.values())
print("总框数:", total_boxes)
# 判断逻辑
if total_boxes > 15:
    print("课室较拥挤")
elif 10 <= total_boxes <= 15:
    print("课室正常使用")
elif 1 <= total_boxes < 10:
    print("课室较空闲")
else:
    print("空闲教室")
