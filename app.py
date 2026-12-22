import os
import re
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import pymysql
import pytesseract
import qrcode
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


# =========================================================
# PAGE CONFIG + PROFESSIONAL THEME
# =========================================================
st.set_page_config(
    page_title="ParkFlow | Smart Parking",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stSidebar"] { background: #101c2e; }
    [data-testid="stSidebar"] * { color: #eef4ff !important; }
    .block-container { padding-top: 1.7rem; padding-bottom: 2rem; }
    .hero {
        background: linear-gradient(115deg,#101c2e 0%,#193b62 100%);
        padding: 1.5rem 1.8rem; border-radius: 18px; color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #c7d7eb; margin: .35rem 0 0 0; }
    .metric-card {
        background: white; border: 1px solid #e6edf5; border-radius: 15px;
        padding: 1rem 1.1rem; box-shadow: 0 3px 14px rgba(16,28,46,.04);
        min-height: 112px;
    }
    .metric-label { color: #66758a; font-size: .85rem; font-weight: 600; }
    .metric-value { color: #14243a; font-size: 1.9rem; font-weight: 800; margin-top: .25rem; }
    .metric-note { color: #8290a3; font-size: .75rem; }
    .section-title { color: #14243a; font-size: 1.15rem; font-weight: 750; margin: .5rem 0 .8rem; }
    .info-panel {
        background: white; border: 1px solid #e6edf5; border-radius: 15px;
        padding: 1.1rem 1.2rem;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: #1769aa; border: 0; border-radius: 10px; font-weight: 650;
    }
    .small-muted { color: #738197; font-size: .83rem; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# CONFIGURATION
# =========================================================
# Prefer .streamlit/secrets.toml for credentials.
def get_setting(key, default=None):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return os.getenv(key, default)


DB_CONFIG = {
    "host": get_setting("DB_HOST", "localhost"),
    "user": get_setting("DB_USER", "root"),
    "password": get_setting("DB_PASSWORD", "1234"),
    "database": get_setting("DB_NAME", "smart_parking"),
    "port": int(get_setting("DB_PORT", 3306)),
    "cursorclass": pymysql.cursors.DictCursor,
    "autocommit": False,
}

TESSERACT_PATH = get_setting(
    "TESSERACT_PATH",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

VEHICLE_MODEL_PATH = get_setting("VEHICLE_MODEL_PATH", "yolov8n.pt")
PLATE_MODEL_PATH = get_setting("PLATE_MODEL_PATH", "best.pt")

CAR_CAPACITY = 25
BIKE_CAPACITY = 15


# =========================================================
# DATABASE HELPERS
# =========================================================
def get_connection():
    return pymysql.connect(**DB_CONFIG)


def init_history_table():
    """Creates history table if it does not already exist."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS parking_history (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    vehicle_number VARCHAR(20) NOT NULL,
                    vehicle_type VARCHAR(20) NOT NULL,
                    token_number VARCHAR(20) NOT NULL,
                    slot_index INT NOT NULL,
                    entry_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    exit_time DATETIME NULL,
                    status VARCHAR(20) NOT NULL DEFAULT 'PARKED',
                    INDEX idx_history_token (token_number),
                    INDEX idx_history_vehicle (vehicle_number)
                )
            """)
        conn.commit()
    finally:
        conn.close()


def fetch_one(query, params=()):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchone()
    finally:
        conn.close()


def fetch_all(query, params=()):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()
    finally:
        conn.close()


def execute_query(query, params=()):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(query, params)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_vehicle(number):
    return fetch_one("""
        SELECT vehicle_number, vehicle_type, owner_name, mobile_number
        FROM vehicle_master WHERE vehicle_number=%s
    """, (number,))


def get_active_parking(number, table):
    return fetch_one(
        f"SELECT slot_index, token_number, vehicle_number FROM {table} WHERE vehicle_number=%s",
        (number,)
    )


def parking_table(vehicle_type):
    if vehicle_type == "Car":
        return "car_parking", CAR_CAPACITY, "C"
    if vehicle_type == "Bike":
        return "bike_parking", BIKE_CAPACITY, "B"
    raise ValueError("Vehicle type must be Car or Bike.")


def allocate_slot(number, vehicle_type):
    table, capacity, prefix = parking_table(vehicle_type)

    existing = get_active_parking(number, table)
    if existing:
        return {
            "slot": existing["slot_index"],
            "token": existing["token_number"],
            "already_parked": True,
        }

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # Lock table rows during allocation to reduce duplicate slot allocation.
            cur.execute(f"SELECT slot_index FROM {table} FOR UPDATE")
            occupied = {row["slot_index"] for row in cur.fetchall()}
            free_slot = next((i for i in range(1, capacity + 1) if i not in occupied), None)

            if free_slot is None:
                return None

            token = f"{prefix}{free_slot:03d}"
            cur.execute(
                f"""INSERT INTO {table}
                    (slot_index, token_number, vehicle_number)
                    VALUES (%s,%s,%s)""",
                (free_slot, token, number)
            )
            cur.execute("""
                INSERT INTO parking_history
                (vehicle_number, vehicle_type, token_number, slot_index, status)
                VALUES (%s,%s,%s,%s,'PARKED')
            """, (number, vehicle_type, token, free_slot))
        conn.commit()
        return {"slot": free_slot, "token": token, "already_parked": False}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def release_slot(token):
    token = token.strip().upper()
    if re.fullmatch(r"C\d{3}", token):
        table = "car_parking"
    elif re.fullmatch(r"B\d{3}", token):
        table = "bike_parking"
    else:
        return None, "Invalid token format."

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT slot_index, vehicle_number FROM {table} WHERE token_number=%s FOR UPDATE",
                (token,)
            )
            row = cur.fetchone()
            if not row:
                return None, "Token not found. It may be invalid or already used."

            cur.execute(
                f"DELETE FROM {table} WHERE token_number=%s",
                (token,)
            )
            cur.execute("""
                UPDATE parking_history
                SET exit_time=NOW(), status='EXITED'
                WHERE token_number=%s AND status='PARKED'
                ORDER BY id DESC LIMIT 1
            """, (token,))
        conn.commit()
        return row, None
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def dashboard_data():
    car_rows = fetch_all("SELECT slot_index, token_number, vehicle_number FROM car_parking ORDER BY slot_index")
    bike_rows = fetch_all("SELECT slot_index, token_number, vehicle_number FROM bike_parking ORDER BY slot_index")
    total_registered = fetch_one("SELECT COUNT(*) AS n FROM vehicle_master")["n"]
    return car_rows, bike_rows, total_registered


# =========================================================
# MODEL + IMAGE HELPERS
# =========================================================
@st.cache_resource(show_spinner="Loading YOLO models...")
def load_models():
    vehicle_model = YOLO(VEHICLE_MODEL_PATH)
    plate_model = YOLO(PLATE_MODEL_PATH)
    return vehicle_model, plate_model


def pil_to_cv2(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def detect_vehicle_and_plate(image_bgr):
    vehicle_model, plate_model = load_models()

    vehicle_results = vehicle_model(image_bgr, verbose=False)
    detected_type = None
    best_conf = 0.0

    for result in vehicle_results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            # COCO class 2 = car, 3 = motorcycle
            if cls == 2 and conf > best_conf:
                detected_type, best_conf = "Car", conf
            elif cls == 3 and conf > best_conf:
                detected_type, best_conf = "Bike", conf

    if not detected_type:
        return None, None, None, "No car or motorcycle detected in the image."

    plate_results = plate_model(image_bgr, verbose=False)
    h, w = image_bgr.shape[:2]

    best_crop = None
    best_plate_conf = 0.0
    for result in plate_results:
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < best_plate_conf:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size:
                best_crop, best_plate_conf = crop, conf

    if best_crop is None:
        return detected_type, None, None, "Vehicle detected, but number plate was not detected."

    gray = cv2.cvtColor(best_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    raw_text = pytesseract.image_to_string(
        thresh,
        config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    match = re.search(r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}", cleaned)

    if not match:
        return detected_type, best_crop, None, f"Plate detected, but OCR could not read a valid number. OCR: {cleaned or 'No text'}"

    return detected_type, best_crop, match.group(), None


def make_ticket_bytes(number, vehicle_type, slot, token):
    qr = qrcode.QRCode(version=None, box_size=8, border=3)
    qr.add_data(token)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")

    ticket = Image.new("RGB", (720, 900), "white")
    draw = ImageDraw.Draw(ticket)

    # Use default font for portability across Windows/Linux.
    try:
        title_font = ImageFont.truetype("arial.ttf", 34)
        body_font = ImageFont.truetype("arial.ttf", 25)
        small_font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        title_font = body_font = small_font = ImageFont.load_default()

    draw.rounded_rectangle((25, 25, 695, 875), radius=24, outline="#d9e2ef", width=4)
    draw.rectangle((25, 25, 695, 145), fill="#12243a")
    draw.text((65, 60), "PARKFLOW", font=title_font, fill="white")
    draw.text((65, 165), "SMART PARKING TICKET", font=body_font, fill="#1769aa")
    draw.line((65, 215, 655, 215), fill="#d9e2ef", width=3)

    details = [
        ("Vehicle Number", number),
        ("Vehicle Type", vehicle_type),
        ("Parking Slot", f"{'C' if vehicle_type == 'Car' else 'B'}{slot:03d}"),
        ("Token Number", token),
        ("Entry Time", datetime.now().strftime("%d-%m-%Y %I:%M %p")),
    ]
    y = 255
    for label, value in details:
        draw.text((70, y), label.upper(), font=small_font, fill="#718096")
        draw.text((70, y + 30), value, font=body_font, fill="#14243a")
        y += 105

    qr_img.thumbnail((270, 270))
    ticket.paste(qr_img, ((720 - qr_img.width) // 2, 635))
    draw.text((255, 830), "SCAN THIS QR AT EXIT", font=small_font, fill="#1769aa")

    output = BytesIO()
    ticket.save(output, format="PNG")
    return output.getvalue()


def decode_qr(pil_image):
    image_bgr = pil_to_cv2(pil_image)
    detector = cv2.QRCodeDetector()
    value, points, _ = detector.detectAndDecode(image_bgr)
    return value.strip() if value else ""


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 🚘 PARKFLOW")
    st.caption("SMART PARKING MANAGEMENT")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Vehicle Entry", "Vehicle Exit", "Parking Slots", "Vehicle Records", "Parking History"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("YOLOv8  •  OCR  •  QR  •  MySQL")
    st.caption("Project Demo Edition")


# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <h1>Smart Parking Management</h1>
    <p>Intelligent vehicle recognition, automated parking allocation and QR-based exit.</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE CONNECTION CHECK
# =========================================================
try:
    init_history_table()
    db_ok = True
except Exception as exc:
    db_ok = False
    st.error(
        "Cannot connect to MySQL or required tables are missing. "
        "Check the database settings and table structure below."
    )
    st.exception(exc)

if not db_ok:
    st.stop()


# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":
    try:
        cars, bikes, registered = dashboard_data()
        car_available = CAR_CAPACITY - len(cars)
        bike_available = BIKE_CAPACITY - len(bikes)
        parked = len(cars) + len(bikes)
        available = car_available + bike_available

        c1, c2, c3, c4 = st.columns(4)
        metrics = [
            (c1, "TOTAL CAPACITY", CAR_CAPACITY + BIKE_CAPACITY, "Car + Bike slots"),
            (c2, "AVAILABLE SLOTS", available, "Ready for new vehicles"),
            (c3, "CURRENTLY PARKED", parked, "Active parking records"),
            (c4, "REGISTERED VEHICLES", registered, "Vehicle master records"),
        ]
        for col, label, value, note in metrics:
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                    unsafe_allow_html=True
                )

        st.markdown("<div class='section-title'>Parking occupancy</div>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="info-panel">**🚗 Car Parking**</div>', unsafe_allow_html=True)
            st.progress(min(len(cars) / CAR_CAPACITY, 1.0))
            st.write(f"{len(cars)} occupied · {car_available} available · {CAR_CAPACITY} total")
        with right:
            st.markdown('<div class="info-panel">**🏍️ Bike Parking**</div>', unsafe_allow_html=True)
            st.progress(min(len(bikes) / BIKE_CAPACITY, 1.0))
            st.write(f"{len(bikes)} occupied · {bike_available} available · {BIKE_CAPACITY} total")

        st.markdown("<div class='section-title'>Currently parked vehicles</div>", unsafe_allow_html=True)
        active = []
        for r in cars:
            active.append({"Type": "Car", "Slot": f"C{r['slot_index']:03d}", "Token": r["token_number"], "Vehicle Number": r["vehicle_number"]})
        for r in bikes:
            active.append({"Type": "Bike", "Slot": f"B{r['slot_index']:03d}", "Token": r["token_number"], "Vehicle Number": r["vehicle_number"]})
        if active:
            st.dataframe(pd.DataFrame(active), use_container_width=True, hide_index=True)
        else:
            st.info("No vehicles are currently parked.")
    except Exception as exc:
        st.error("Could not load dashboard data. Verify the car_parking, bike_parking and vehicle_master tables.")
        st.exception(exc)


# =========================================================
# VEHICLE ENTRY
# =========================================================
elif page == "Vehicle Entry":
    st.markdown("### 🚘 Vehicle Entry")
    st.caption("Capture a vehicle image. YOLO identifies the vehicle and number-plate model + OCR reads the registration number.")
    uploaded = st.file_uploader("Upload vehicle image", type=["jpg", "jpeg", "png"], key="entry_upload")
    camera = st.camera_input("Or capture using your camera", key="entry_camera")

    source = camera if camera is not None else uploaded

    if source is not None:
        pil = Image.open(source).convert("RGB")
        st.image(pil, caption="Selected vehicle image", use_container_width=True)

        if st.button("🔍 Detect Vehicle & Number Plate", type="primary", use_container_width=True):
            try:
                with st.spinner("Running YOLO detection and OCR..."):
                    bgr = pil_to_cv2(pil)
                    vehicle_type, plate_crop, number, error = detect_vehicle_and_plate(bgr)

                if plate_crop is not None:
                    st.image(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB), caption="Detected number plate", width=360)

                if error:
                    st.warning(error)
                    st.session_state.pop("entry_result", None)
                else:
                    st.session_state["entry_result"] = {
                        "number": number,
                        "vehicle_type": vehicle_type
                    }
                    st.success(f"Detected {vehicle_type}: {number}")
            except Exception as exc:
                st.error("Detection failed. Check model files and Tesseract installation.")
                st.exception(exc)

    result = st.session_state.get("entry_result")
    if result:
        number = result["number"]
        detected_type = result["vehicle_type"]
        st.markdown("---")
        st.markdown("#### Confirm vehicle details")
        st.write(f"**Detected number:** `{number}`  ·  **Detected type:** `{detected_type}`")

        try:
            existing = get_vehicle(number)
        except Exception as exc:
            st.error("Could not query vehicle_master.")
            st.exception(exc)
            existing = None

        if existing:
            st.info(f"Registered owner: **{existing['owner_name']}** · Vehicle type: **{existing['vehicle_type']}**")
            if st.button("Allocate / Confirm Parking", type="primary"):
                try:
                    allocation = allocate_slot(number, existing["vehicle_type"])
                    if allocation is None:
                        st.error("Parking is full for this vehicle type.")
                    else:
                        ticket = make_ticket_bytes(
                            number, existing["vehicle_type"], allocation["slot"], allocation["token"]
                        )
                        st.success(f"Parking confirmed. Token: {allocation['token']} · Slot: {allocation['slot']}")
                        st.download_button(
                            "⬇️ Download Parking QR Ticket",
                            data=ticket,
                            file_name=f"{allocation['token']}_ticket.png",
                            mime="image/png",
                            use_container_width=True
                        )
                except Exception as exc:
                    st.error("Parking allocation failed.")
                    st.exception(exc)
        else:
            st.warning("New vehicle. Enter owner details to register.")
            with st.form("new_vehicle_form"):
                owner = st.text_input("Owner name")
                mobile = st.text_input("Mobile number", max_chars=10)
                submitted = st.form_submit_button("Register & Allocate Parking", type="primary", use_container_width=True)

            if submitted:
                if not owner.strip():
                    st.error("Owner name is required.")
                elif not re.fullmatch(r"[6-9]\d{9}", mobile.strip()):
                    st.error("Enter a valid 10-digit Indian mobile number.")
                else:
                    try:
                        execute_query(
                            """INSERT INTO vehicle_master
                               (vehicle_number, vehicle_type, owner_name, mobile_number)
                               VALUES (%s,%s,%s,%s)""",
                            (number, detected_type, owner.strip(), mobile.strip())
                        )
                        allocation = allocate_slot(number, detected_type)
                        if allocation is None:
                            st.error("Vehicle registered, but parking is full. No slot was allocated.")
                        else:
                            ticket = make_ticket_bytes(number, detected_type, allocation["slot"], allocation["token"])
                            st.success(f"Registered and parked successfully. Token: {allocation['token']}")
                            st.download_button(
                                "⬇️ Download Parking QR Ticket",
                                data=ticket,
                                file_name=f"{allocation['token']}_ticket.png",
                                mime="image/png",
                                use_container_width=True
                            )
                    except pymysql.err.IntegrityError:
                        st.error("This vehicle number is already registered. Refresh and check the vehicle record.")
                    except Exception as exc:
                        st.error("Registration or parking allocation failed.")
                        st.exception(exc)


# =========================================================
# VEHICLE EXIT
# =========================================================
elif page == "Vehicle Exit":
    st.markdown("### 📲 Vehicle Exit")
    st.caption("Scan or upload the parking ticket QR code. A valid token releases the matching parking slot.")
    qr_upload = st.file_uploader("Upload QR ticket image", type=["png", "jpg", "jpeg"], key="exit_upload")
    qr_camera = st.camera_input("Or scan QR using camera", key="exit_camera")
    qr_source = qr_camera if qr_camera is not None else qr_upload

    if qr_source is not None:
        qr_pil = Image.open(qr_source).convert("RGB")
        st.image(qr_pil, caption="QR ticket", width=300)
        token = decode_qr(qr_pil)
        if token:
            st.success(f"QR detected: {token}")
            if st.button("Confirm Vehicle Exit", type="primary", use_container_width=True):
                try:
                    row, error = release_slot(token)
                    if error:
                        st.error(error)
                    else:
                        st.success("EXIT APPROVED — parking slot released.")
                        st.write(f"**Vehicle:** {row['vehicle_number']}")
                        st.write(f"**Released slot:** {row['slot_index']}")
                        st.write(f"**Token:** {token}")
                except Exception as exc:
                    st.error("Could not release parking slot.")
                    st.exception(exc)
        else:
            st.warning("No QR code found in this image. Try a clear, straight-on image of the ticket.")

    st.info("For the demo, first generate a ticket in Vehicle Entry, then upload that ticket here or show it to the camera.")


# =========================================================
# PARKING SLOTS
# =========================================================
elif page == "Parking Slots":
    st.markdown("### 🅿️ Parking Slot Overview")
    try:
        cars, bikes, _ = dashboard_data()
        car_used = {r["slot_index"]: r for r in cars}
        bike_used = {r["slot_index"]: r for r in bikes}

        tab1, tab2 = st.tabs(["🚗 Car Slots", "🏍️ Bike Slots"])
        with tab1:
            cols = st.columns(5)
            for i in range(1, CAR_CAPACITY + 1):
                with cols[(i - 1) % 5]:
                    if i in car_used:
                        st.error(f"C{i:03d}\n\nOccupied")
                        st.caption(car_used[i]["vehicle_number"])
                    else:
                        st.success(f"C{i:03d}\n\nAvailable")
        with tab2:
            cols = st.columns(5)
            for i in range(1, BIKE_CAPACITY + 1):
                with cols[(i - 1) % 5]:
                    if i in bike_used:
                        st.error(f"B{i:03d}\n\nOccupied")
                        st.caption(bike_used[i]["vehicle_number"])
                    else:
                        st.success(f"B{i:03d}\n\nAvailable")
    except Exception as exc:
        st.error("Could not load parking slots.")
        st.exception(exc)


# =========================================================
# VEHICLE RECORDS
# =========================================================
elif page == "Vehicle Records":
    st.markdown("### 📋 Registered Vehicle Records")
    try:
        rows = fetch_all("""
            SELECT vehicle_number, vehicle_type, owner_name, mobile_number
            FROM vehicle_master ORDER BY vehicle_number
        """)
        if rows:
            df = pd.DataFrame(rows)
            df.columns = ["Vehicle Number", "Vehicle Type", "Owner Name", "Mobile Number"]
            search = st.text_input("Search by vehicle number or owner")
            if search:
                mask = (
                    df["Vehicle Number"].str.contains(search, case=False, na=False)
                    | df["Owner Name"].str.contains(search, case=False, na=False)
                )
                df = df[mask]
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Export vehicle records (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="vehicle_records.csv",
                mime="text/csv"
            )
        else:
            st.info("No registered vehicles found.")
    except Exception as exc:
        st.error("Could not load vehicle records.")
        st.exception(exc)


# =========================================================
# PARKING HISTORY
# =========================================================
elif page == "Parking History":
    st.markdown("### 🕘 Parking Entry & Exit History")
    st.caption("History is stored separately; exiting a vehicle removes it from the active parking table but keeps its history.")
    try:
        rows = fetch_all("""
            SELECT vehicle_number, vehicle_type, token_number, slot_index,
                   entry_time, exit_time, status
            FROM parking_history
            ORDER BY id DESC LIMIT 500
        """)
        if rows:
            df = pd.DataFrame(rows)
            df.columns = [
                "Vehicle Number", "Vehicle Type", "Token", "Slot",
                "Entry Time", "Exit Time", "Status"
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Export parking history (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="parking_history.csv",
                mime="text/csv"
            )
        else:
            st.info("No parking history yet. Complete a vehicle entry to create the first record.")
    except Exception as exc:
        st.error("Could not load parking history.")
        st.exception(exc)


st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8290a3;font-size:.8rem;'>"
    "PARKFLOW · Smart Parking Management · YOLOv8 + OCR + QR + MySQL"
    "</div>",
    unsafe_allow_html=True
)
