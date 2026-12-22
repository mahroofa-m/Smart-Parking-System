CREATE DATABASE smart_parking;
USE smart_parking;

-- TABLE 1: Vehicle Master
CREATE TABLE vehicle_master (
    vehicle_number VARCHAR(20) PRIMARY KEY,
    vehicle_type ENUM('Car', 'Bike') NOT NULL
);

-- TABLE 2: Car Parking
CREATE TABLE car_parking (
    slot_index INT PRIMARY KEY,
    token_number VARCHAR(10) UNIQUE,
    vehicle_number VARCHAR(20) UNIQUE,
    entry_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- TABLE 3: Bike Parking
CREATE TABLE bike_parking (
    slot_index INT PRIMARY KEY,
    token_number VARCHAR(10) UNIQUE,
    vehicle_number VARCHAR(20) UNIQUE,
    entry_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE vehicle_master
ADD COLUMN owner_name VARCHAR(100),
ADD COLUMN mobile_number VARCHAR(15);

select * from vehicle_master;
select * from car_parking;
select * from bike_parking;