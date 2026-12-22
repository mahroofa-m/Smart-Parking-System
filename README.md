# 🚗 Smart Parking and Vehicle Access Management System

### AI-Based Smart Parking System using Deep Learning and Streamlit

## 📌 Project Overview

Smart Parking System is an AI-based application developed using Python and Streamlit. It automates vehicle detection, number plate recognition, parking slot allocation and vehicle exit management.

The system uses YOLOv8, OCR, QR Code and MySQL database to provide an intelligent parking management solution.

## 🛠️ Technologies Used

- Python
- Streamlit
- YOLOv8
- OpenCV
- Tesseract OCR
- MySQL
- PyMySQL
- QR Code
- NumPy
- Pandas

## ✨ Key Features

- 🚘 Car and Bike Detection
- 🔍 Number Plate Detection using YOLO
- 🔠 Number Plate Recognition using OCR
- 📝 Vehicle Registration
- 🗄️ MySQL Database Integration
- 🅿️ Automatic Parking Slot Allocation
- 📱 QR Code Ticket Generation
- 🚪 QR Code Based Vehicle Exit
- 📊 Parking Management Dashboard

## 🅿️ Parking Capacity

| Vehicle Type | Available Slots |
|---|---:|
| Car | 25 |
| Bike | 15 |
| Total | 40 |

## 🔄 Project Workflow

1. Capture vehicle image using webcam.
2. Detect vehicle type (Car or Bike).
3. Detect the number plate using YOLOv8.
4. Extract vehicle number using Tesseract OCR.
5. Check vehicle registration in MySQL.
6. Register new vehicles if necessary.
7. Allocate an available parking slot.
8. Generate a QR code parking ticket.
9. Scan QR code during vehicle exit.
10. Release the parking slot.

## 📂 Project Structure

```text
smart-parking-system/
│
├── app.py
├── smart parking.py
├── best.pt
├── yolov8n.pt
├── requirements.txt
├── tables_sql.sql
├── number_plate(best.pt).ipynb
├── README.md
│
├── Screenshots/
│   ├── Dashboard.png
│   ├── Vehicle Entry.png
│   ├── parking history.png
│   ├── parking slots.png
│   ├── vehicle exist with qr code.png
│   └── vehicle type and number plate detection.png
```

## ⚙️ Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Install and configure Tesseract OCR and MySQL Server.

Create the database and tables using `tables_sql.sql`.

## ▶️ Run the Application

```bash
streamlit run app.py
```

## 📸 Project Screenshots

Screenshots of the application are available in the `Screenshots` folder.

## 🎯 Project Objective

To develop an intelligent parking management system that reduces manual work and automates vehicle entry, parking allocation and exit operations using Artificial Intelligence.

## 👩‍💻 Developed By

**Mahroofa M**

Deep Learning Project
