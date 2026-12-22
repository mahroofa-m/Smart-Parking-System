import cv2
import pytesseract
import re
import pymysql
import ultralytics
from ultralytics import YOLO
import qrcode
import os
from PIL import Image, ImageDraw, ImageFont


# -------------------------------
# 1. Load Models
# -------------------------------

vehicle_model = YOLO("Models/yolov8n.pt")
plate_model = YOLO("Models/best.pt")



# -------------------------------
# 2. Tesseract Configuration
# -------------------------------

pytesseract.pytesseract.tesseract_cmd = (r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# -------------------------------
# 3. MySQL Connection
# -------------------------------

db = pymysql.connect(
    host="localhost",
    user="root",
    password="1234",
    database="smart_parking"
)
cursor = db.cursor()

# -------------------------------
# 4. SQL Queries
# -------------------------------

select_query = """
SELECT vehicle_number, vehicle_type,
       owner_name, mobile_number
FROM vehicle_master
WHERE vehicle_number = %s
"""

insert_query = """
INSERT INTO vehicle_master
(vehicle_number, vehicle_type, owner_name, mobile_number)
VALUES (%s, %s, %s, %s)
"""


# ==========================================
# 5. CHECK VEHICLE
# ==========================================

def check_vehicle(number):

    cursor.execute(select_query, (number,))

    data = cursor.fetchone()

    if data:

        print("\n------------------------------")
        print("VEHICLE ALREADY REGISTERED")
        print("------------------------------")

        print("Vehicle Number :", data[0])
        print("Vehicle Type   :", data[1])
        print("Owner Name     :", data[2])
        print("Mobile Number  :", data[3])

        return data

    else:

        print("\nNEW VEHICLE DETECTED!")

        return None

# ==========================================
# 6. REGISTER NEW VEHICLE
# ==========================================

def register_vehicle(number,vehicle_type):

    print("\n========== VEHICLE REGISTRATION ==========")

    print("Vehicle Number:", number)

    owner_name = input("Enter Owner Name: ").strip()

    mobile_number = input("Enter Mobile Number: ").strip()

    if vehicle_type not in ["Car", "Bike"]:
        # break

        print("Enter only Car or Bike!")
        return None
    if not owner_name:
        print("Owner name is required!")
        return None

    if not re.fullmatch(r"[6-9]\d{9}", mobile_number):
        print("Invalid mobile number!")
        return None

    try:

        cursor.execute(
            insert_query,
            (
                number,
                vehicle_type,
                owner_name,
                mobile_number
            )
        )

        db.commit()

        print("\nVehicle Registered Successfully!")

        return check_vehicle(number)

    except pymysql.MySQLError as e:

        db.rollback()

        print("Registration Error:", e)

        return None

# ==========================================
# 7. PARKING SLOT ALLOCATION
# ==========================================

def allocate_parking(number, vehicle_type):

    if vehicle_type == "Car":

        table = "car_parking"
        capacity = 25
        prefix = "C"

    elif vehicle_type == "Bike":

        table = "bike_parking"
        capacity = 15
        prefix = "B"

    else:

        print("Invalid Vehicle Type!")
        return

    # Check whether vehicle is already parked

    cursor.execute(
        f"""
        SELECT slot_index, token_number
        FROM {table}
        WHERE vehicle_number = %s
        """,
        (number,)
    )

    existing = cursor.fetchone()

    if existing:

        print("\nVEHICLE ALREADY PARKED!")

        print("Index Number:", existing[0])
        print("Token Number:", existing[1])
    

        return

    # Get occupied slots

    cursor.execute(
        f"SELECT slot_index FROM {table}"
    )

    occupied_slots = {
        row[0] for row in cursor.fetchall()
    }

    # Find free slot

    available_slot = None

    for i in range(1, capacity + 1):

        if i not in occupied_slots:

            available_slot = i
            break

    if available_slot is None:

        print("\nPARKING FULL!")

        return

    # Generate token

    token_number = f"{prefix}{available_slot:03d}"

    # Insert parking record

    try:

        cursor.execute(
            f"""
            INSERT INTO {table}
            (slot_index, token_number, vehicle_number)
            VALUES (%s, %s, %s)
            """,
            (
                available_slot,
                token_number,
                number
            )
        )

        db.commit()

        print("\n========== PARKING SUCCESS ==========")

        print("Vehicle Number :", number)
        print("Vehicle Type   :", vehicle_type)
        print("Index Number   :", available_slot)
        print("Token Number   :", token_number)
        create_ticket(number,vehicle_type,available_slot,token_number)

    except pymysql.MySQLError as e:

        db.rollback()

        print("Parking Error:", e)


# ==========================================
# 8. QR CODE GENERATION
# ==========================================
def create_ticket(number, vehicle_type, slot, token):

    os.makedirs("parking_tickets", exist_ok=True)

    # Generate QR Code
    qr = qrcode.QRCode(
        version=2,
        box_size=10,
        border=4
    )

    # Store token number in QR
    qr.add_data(token)
    qr.make(fit=True)

    qr_img = qr.make_image(
        fill_color="black",
        back_color="white"
    ).convert("RGB")

    # Create ticket background
    ticket = Image.new("RGB", (600, 650), "white")
    draw = ImageDraw.Draw(ticket)

    # Ticket details
    draw.text((170, 30), "SMART PARKING",
              fill="black")

    draw.text((50, 110),
              f"Vehicle Number: {number}",
              fill="black")

    draw.text((50, 160),
              f"Vehicle Type: {vehicle_type}",
              fill="black")

    draw.text((50, 210),
              f"Parking Slot: {slot}",
              fill="black")

    draw.text((50, 260),
              f"Token Number: {token}",
              fill="black")

    # Add QR image
    qr_img = qr_img.resize((250, 250))

    ticket.paste(qr_img, (175, 330))

    draw.text((190, 600),
              "SCAN AT EXIT",
              fill="black")

    # Save ticket
    path = f"parking_tickets/{token}.png"

    ticket.save(path)

    print("\nParking Ticket Generated!")
    print("Ticket Location:", path)

# ==========================================
# 9. PROCESS VEHICLE
# ==========================================

processed_numbers = set()

def process_vehicle(number,vehicle_type):

    if number in processed_numbers:

        return


    data = check_vehicle(number)

    if data is None:

        data = register_vehicle(number,vehicle_type)

    if data is None:
        return
    processed_numbers.add(number)

    vehicle_type = data[1]

    print("\nVehicle Type:", vehicle_type)

    allocate_parking(number, vehicle_type)



# ==========================================
# 10. VEHICLE + NUMBER PLATE DETECTION
# ==========================================

def detect_number(img):

    # --------------------------------------
    # 1. VEHICLE DETECTION
    # --------------------------------------

    results = vehicle_model(img)

    vehicle_type = None

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])

            # Car detection
            if cls == 2:
                vehicle_type = "Car"
                break

            # Bike detection
            elif cls == 3:
                vehicle_type = "Bike"
                break

        if vehicle_type:
            break

    if vehicle_type is None:
        return False

    print("\nVehicle Detected:", vehicle_type)

    # --------------------------------------
    # 2. NUMBER PLATE DETECTION
    # --------------------------------------

    plate_results = plate_model(img)

    for result in plate_results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop number plate
            h, w = img.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            cropped = img[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            # --------------------------------------
            # 3. DISPLAY NUMBER PLATE
            # --------------------------------------

            cv2.imshow("Number Plate", cropped)

            # --------------------------------------
            # 4. IMAGE PREPROCESSING
            # --------------------------------------

            gray = cv2.cvtColor(
                cropped,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.resize(
                gray,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            gray = cv2.bilateralFilter(
                gray, 11, 17, 17
            )

            _, thresh = cv2.threshold(
                gray,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            # --------------------------------------
            # 5. OCR NUMBER EXTRACTION
            # --------------------------------------

            text = pytesseract.image_to_string(
                thresh,
                config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            )

            text = re.sub(
                r'[^A-Z0-9]',
                '',
                text.upper()
            )

            print("OCR Text:", text)

            # --------------------------------------
            # 6. REGULAR EXPRESSION
            # --------------------------------------

            match = re.search(
                r'[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}',
                text
            )

            if match:

                number = match.group()

                print("\nNumber Plate:", number)

                # --------------------------------------
                # 7. PROCESS VEHICLE
                # --------------------------------------

                process_vehicle(
                    number,
                    vehicle_type
                )

                return True

    return False

# ==========================================
# 11. RELEASE PARKING
# ==========================================
def release_parking(token):

    # Identify parking table
    if token.startswith("C"):
        table = "car_parking"

    elif token.startswith("B"):
        table = "bike_parking"

    else:
        print("Invalid Token!")
        return False

    try:

        # Check token in database
        cursor.execute(
            f"""
            SELECT slot_index, vehicle_number
            FROM {table}
            WHERE token_number = %s
            """,
            (token,)
        )

        data = cursor.fetchone()

        if data is None:

            print("Invalid or Already Used Token!")
            return False

        slot = data[0]
        number = data[1]

        # Delete parking record
        cursor.execute(
            f"""
            DELETE FROM {table}
            WHERE token_number = %s
            """,
            (token,)
        )

        db.commit()

        print("\n========== VEHICLE EXIT ==========")

        print("Vehicle Number :", number)
        print("Released Slot  :", slot)
        print("Token Number   :", token)

        print("\nParking Slot Released Successfully!")

        return True

    except pymysql.MySQLError as e:

        db.rollback()

        print("Exit Error:", e)

        return False
# ==========================================
# 12. EXIT CAMERA
# ==========================================

def exit_camera():

    video = cv2.VideoCapture(0)

    detector = cv2.QRCodeDetector()

    print("Waiting for QR Code...")

    while True:

        success, img = video.read()

        if not success:
            break

        token, points, _ = detector.detectAndDecode(img)

        cv2.imshow("PARKING EXIT CAMERA", img)

        if token:

            print("QR Detected:", token)

            if release_parking(token):
                print("EXIT ALLOWED!")

            else:
                print("EXIT DENIED!")

            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()


# ==========================================
# 13. ENTRY CAMERA
# ==========================================

def entry_camera():

    video = cv2.VideoCapture(0)

    while True:

        success, img = video.read()

        if not success:
            break

        cv2.imshow("VEHICLE ENTRY", img)

        if detect_number(img):
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()


# ==========================================
# 14. MAIN PROGRAM
# ==========================================

try:

    print("\n===== SMART PARKING SYSTEM =====")

    print("1. Vehicle Entry")
    print("2. Vehicle Exit")

    choice = input("Select Option: ")

    if choice == "1":

        entry_camera()

    elif choice == "2":

        exit_camera()

    else:

        print("Invalid Choice!")

finally:

    cursor.close()
    db.close()