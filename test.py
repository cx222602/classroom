from ultralytics import YOLO
model = YOLO(r"E:\yolo\all_part\yolov8n.pt")
results = model.predict(source=r"E:\cx222\Pictures\testphonto\test3.jpg", show=True,save=True, save_txt=True, project='qincer', name='detect_aug3')
